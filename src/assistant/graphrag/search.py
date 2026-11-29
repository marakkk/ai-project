"""Локальный и глобальный поиск по графу знаний. Требования FR-4, FR-5."""

import json
import logging
import re
from collections import Counter

from assistant.graphrag.extraction import _canon_for_match, _norm_code
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase

logger = logging.getLogger(__name__)

_CODE_RE = re.compile(r"[A-Za-zА-Яа-я]{1,5}-\d+[A-Za-z]?")

_LOCAL_PROMPT = """Ты — ассистент диспетчера сервисной службы «ПолярТех».
Отвечай ТОЛЬКО по приведённым фактам из графа знаний. Не выдумывай коды,
числа и модели. Если данных нет — так и скажи.

Факты:
{context}

Вопрос: {question}

Ответ:"""

_GLOBAL_MAP_PROMPT = """Вопрос: {question}

Сводка сообщества графа знаний:
{summary}

Ответь, что из сводки относится к вопросу, и оцени полезность (0–10).
Верни JSON {{"answer": "...", "score": N}}."""

_GLOBAL_REDUCE_PROMPT = """Вопрос: {question}

Полезные частичные ответы по сводкам сообществ:
{partials}

Сформулируй цельный ответ по вопросу. Не добавляй факты, которых нет выше."""


def _text_of(response) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    for attr in ("content", "text", "answer"):
        v = getattr(response, attr, None)
        if isinstance(v, str):
            return v
    return ""


def _unknown_code_in(question: str, kb: KnowledgeBase) -> bool:
    known = {
        _norm_code(str(attrs.get("name", "")))
        for _, attrs in kb.graph.nodes(data=True)
    }
    for match in _CODE_RE.finditer(question):
        if _norm_code(match.group(0)) not in known:
            return True
    return False


def _find_anchors(question: str, kb: KnowledgeBase) -> list[str]:
    q_canon = _canon_for_match(question)
    anchors: list[str] = []

    for node_id, attrs in kb.graph.nodes(data=True):
        name = str(attrs.get("name", "")).strip()
        if not name:
            continue

        name_canon = _canon_for_match(name)
        entity_type = str(node_id).split(":", 1)[0]

        if entity_type in {"Model", "Part", "ErrorCode", "Procedure"}:
            pattern = rf"(?<!\w){re.escape(name_canon)}(?!\w)"
            matched = bool(re.search(pattern, q_canon))
        else:
            matched = name_canon in q_canon
            if not matched and entity_type == "Component":
                words = name.lower().split()
                if words and len(words[0]) >= 5:
                    stem = words[0].rstrip("ьяа")
                    pattern = rf"(?<!\w){re.escape(stem)}(?:ь|я|а|у|ю|ем|ом)?"
                    if len(words) > 1:
                        pattern += r"\s+" + re.escape(" ".join(words[1:]))
                    matched = bool(re.search(pattern + r"(?!\w)", question.lower()))

        if matched:
            anchors.append(node_id)

    return anchors


def _collect(anchors, graph, depth, question=""):
    visited = set(anchors)
    frontier = set(anchors)
    edges: list[tuple[str, str, dict]] = []
    seen_edges = set()

    models = {n for n in anchors if graph.nodes[n].get("type") == "Model"}
    components = {n for n in anchors if graph.nodes[n].get("type") == "Component"}
    for node in anchors:
        if graph.nodes[node].get("type") == "ErrorCode":
            components.update(
                v for v in graph.successors(node)
                if graph[node][v].get("type") == "INDICATES"
            )

    model_parts = {
        v for model in models for v in graph.successors(model)
        if graph[model][v].get("type") == "HAS_PART"
    }
    if components:
        model_parts = {
            p for p in model_parts
            if any(
                graph[p][v].get("type") == "IS_A" and v in components
                for v in graph.successors(p)
            )
        }

    q = question.lower()
    only_line = bool(models and re.search(r"линейк", q) and not components)
    only_procedure = bool(re.search(r"регламент", q) and not models)
    explicit_parts = {n for n in anchors if graph.nodes[n].get("type") == "Part"}
    only_replacement = bool(explicit_parts and re.search(r"замен", q) and not models)
    replacement_types = {"REPLACED_BY"}
    if re.search(r"постав|производител", q):
        replacement_types.add("SUPPLIED_BY")
    only_part_models = bool(explicit_parts and re.search(r"модел", q) and not models)
    for _ in range(depth):
        nxt: set[str] = set()
        for u in sorted(frontier):
            candidates = []
            for v in graph.successors(u):
                kind = graph[u][v].get("type")
                if kind == "HAS_PART" and ((models and v not in model_parts)
                                           or (explicit_parts and v not in explicit_parts)):
                    continue
                if only_replacement and kind not in replacement_types:
                    continue
                if only_part_models and kind != "HAS_PART":
                    continue
                if only_line and kind != "BELONGS_TO":
                    continue
                if only_procedure and kind not in {"INDICATES", "FIXED_BY"}:
                    continue
                if kind == "FAILED" and components and v not in components:
                    continue
                candidates.append((u, v))

            for v in graph.predecessors(u):
                kind = graph[v][u].get("type")
                if only_line or only_replacement:
                    continue
                if only_part_models and kind != "HAS_PART":
                    continue
                if only_procedure:
                    if kind == "INDICATES":
                        candidates.append((v, u))
                    continue
                if kind == "HAS_PART" and u in explicit_parts:
                    candidates.append((v, u))
                    continue
                if explicit_parts:
                    continue
                if kind != "IS_A":
                    continue
                if graph.nodes[v].get("type") != "Part":
                    continue
                if models and v not in model_parts:
                    continue
                candidates.append((v, u))

            for src, dst in candidates:
                if (src, dst) not in seen_edges:
                    edges.append((src, dst, dict(graph[src][dst])))
                    seen_edges.add((src, dst))
                neighbor = dst if src == u else src
                if neighbor not in visited:
                    visited.add(neighbor)
                    nxt.add(neighbor)
        frontier = nxt
        if not frontier:
            break
    return visited, edges


def _format(visited, edges, graph):
    lines = ["Узлы:"]
    for n in sorted(visited):
        attrs = graph.nodes[n]
        lines.append(f"- {n} ({attrs.get('type', '?')})")
    lines.append("Связи:")
    facts: list[str] = []
    sources: set[str] = set()
    for u, v, data in edges:
        rtype = data.get("type", "?")
        weight = data.get("weight", 1)
        lines.append(f"- {u} --{rtype}--> {v} (вес {weight})")
        facts.append(f"{u} -{rtype}-> {v}")
        for chunk in data.get("sources", []) or []:
            sources.add(chunk.split("#")[0])
    return "\n".join(lines), facts, sorted(sources)


def local_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Локальный поиск: якоря → BFS вглубь → один вызов LLM.

    Refused без вызова модели, если в вопросе есть неизвестный код или нет якорей.
    """
    if _unknown_code_in(question, kb):
        return Answer(text="В базе знаний нет такого кода.", refused=True)

    anchors = _find_anchors(question, kb)
    if not anchors:
        return Answer(text="Вопрос не содержит сущностей из базы знаний.", refused=True)

    visited, edges = _collect(anchors, kb.graph, depth=3, question=question)
    context, facts, sources = _format(visited, edges, kb.graph)

    try:
        response = llm.chat([{
            "role": "user",
            "content": _LOCAL_PROMPT.format(context=context, question=question),
        }])
    except Exception as e:  # noqa: BLE001
        logger.warning("local_search LLM failed: %s", e)
        return Answer(text="", sources=sources, facts=facts, refused=True)

    return Answer(
        text=_text_of(response).strip(),
        sources=sources,
        facts=facts,
        refused=False,
    )


def _parse_partial(text: str) -> tuple[str, int] | None:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict):
        return None
    answer = str(data.get("answer", "")).strip()
    try:
        score = int(data.get("score", 0))
    except (TypeError, ValueError):
        return None
    return answer, score


def _global_evidence(question, kb):
    """Select graph evidence and calculate counts without the language model."""
    graph = kb.graph
    anchors = _find_anchors(question, kb)
    lines = {n for n in anchors if n.startswith("ProductLine:")}
    q = question.lower()
    aggregate = bool(re.search(r"отказ|отказыва|лома", q) and (
        lines or re.search(r"чаще|больше всего|частот|сколько", q)
    ))
    retired = bool(lines and re.search(r"снят|сняты|производств|устарев", q))
    if not (aggregate or retired):
        return _collect(anchors, graph, depth=3, question=question), ""
    models = {
        u for u, v, d in graph.edges(data=True)
        if d.get("type") == "BELONGS_TO" and (not lines or v in lines)
    }
    if not lines:
        models.update(n for n in graph if n.startswith("Model:"))
    explicit = {n for n in anchors if n.startswith("Model:")}
    if explicit:
        models &= explicit
    edges = []
    by_model = Counter()
    by_component = Counter()
    parts = {
        v for u, v, d in graph.edges(data=True)
        if u in models and d.get("type") == "HAS_PART"
    }
    replaced = {u for u, v, d in graph.edges(data=True)
                if d.get("type") == "REPLACED_BY"}
    for u, v, d in graph.edges(data=True):
        kind = d.get("type")
        if kind == "BELONGS_TO" and u in models:
            edges.append((u, v, d))
        elif aggregate and kind == "FAILED" and u in models:
            edges.append((u, v, d))
            by_model[u] += d.get("weight", 1)
            by_component[v] += d.get("weight", 1)
        elif retired and ((kind == "HAS_PART" and u in models and v in replaced)
                          or (kind == "REPLACED_BY" and u in parts)):
            edges.append((u, v, d))
    stats = []
    if aggregate:
        for label, counts in (("Отказы по моделям", by_model),
                              ("Отказы по компонентам", by_component)):
            stats.append(label + ": " + "; ".join(
                f"{n}: {count}" for n, count in counts.most_common()
            ))
        stats.append(f"Всего отказов: {sum(by_model.values())}")
    if retired:
        stats.append("Детали из руководств с указанной заменой: "
                     + ", ".join(sorted(parts & replaced)))
    return ({n for u, v, _ in edges for n in (u, v)}, edges), "\n".join(stats)


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Map по всем сводкам, reduce с проверяемыми фактами графа."""
    if _unknown_code_in(question, kb):
        return Answer(text="В базе знаний нет такого кода.", refused=True)
    if not kb.communities:
        return Answer(text="Нет сообществ.", refused=True)

    (visited, edges), stats = _global_evidence(question, kb)
    context, facts, sources = _format(visited, edges, kb.graph)
    partials: list[str] = []
    for community in kb.communities:
        summary = community.summary
        if edges:
            summary += "\nПроверенные факты графа:\n" + context
        if stats:
            summary += "\nРассчитанная статистика:\n" + stats
        try:
            response = llm.chat(
                [{"role": "user", "content": _GLOBAL_MAP_PROMPT.format(
                    question=question, summary=summary)}],
                json_schema=MAP_SCHEMA,
            )
        except Exception as e:  # noqa: BLE001
            logger.warning("global_search map failed: %s", e)
            continue
        parsed = _parse_partial(_text_of(response))
        if parsed is None:
            continue
        answer_text, score = parsed
        if score > 0 and answer_text:
            partials.append(answer_text)

    if not partials:
        return Answer(text="В сводках нет ответа.", refused=True)

    evidence = "\n".join(f"- {p}" for p in partials)
    if edges:
        evidence += "\nПроверенные факты (приоритет над сводками):\n" + context
    if stats:
        evidence += "\nИтоговая статистика (не складывай повторно):\n" + stats
    try:
        response = llm.chat([{
            "role": "user",
            "content": _GLOBAL_REDUCE_PROMPT.format(
                question=question, partials=evidence,
            ),
        }])
    except Exception as e:  # noqa: BLE001
        logger.warning("global_search reduce failed: %s", e)
        return Answer(text="", refused=True)

    text = _text_of(response).strip()
    return Answer(text=text, sources=sources, facts=facts, refused=not bool(text))
