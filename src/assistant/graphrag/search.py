"""Локальный и глобальный поиск по графу знаний. Требования FR-4, FR-5."""

import json
import logging
import re

import networkx as nx

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import MAP_SCHEMA, Answer, KnowledgeBase
from assistant.graphrag.extraction import _norm_code

logger = logging.getLogger(__name__)

_CODE_RE = re.compile(r"[A-Za-zА-Яа-я]{2,5}-\d+[A-Za-z]?")
_CODE_TYPES = {"Part", "Model", "ErrorCode", "Procedure", "ProductLine"}
_NAME_TYPES = {"Component", "Supplier"}

_LOCAL_PROMPT = """Ты — ассистент диспетчера сервисной службы «ПолярТех».
Отвечай ТОЛЬКО по приведённым фактам из графа знаний. Не выдумывай коды
деталей, моделей и чисел. Если данных нет — так и скажи.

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
    known = {_norm_code(n) for n in kb.graph.nodes}
    for match in _CODE_RE.finditer(question):
        if _norm_code(match.group(0)) not in known:
            return True
    return False


def _find_anchors(question: str, kb: KnowledgeBase) -> list[str]:
    q_lower = question.lower()
    q_norm = _norm_code(question)
    anchors: list[str] = []
    for node_id, attrs in kb.graph.nodes(data=True):
        name = str(attrs.get("name", ""))
        etype = attrs.get("type", "")
        if etype in _CODE_TYPES:
            if _norm_code(name) and _norm_code(name) in q_norm:
                anchors.append(node_id)
        else:
            if name and name.lower() in q_lower:
                anchors.append(node_id)
    return anchors


def _collect(anchors: list[str], graph: nx.DiGraph, depth: int):
    visited = set(anchors)
    frontier = set(anchors)
    edges: list[tuple[str, str, dict]] = []
    for _ in range(depth):
        nxt: set[str] = set()
        for u in frontier:
            for v in graph.successors(u):
                edges.append((u, v, dict(graph[u][v])))
                if v not in visited:
                    visited.add(v)
                    nxt.add(v)
        frontier = nxt
        if not frontier:
            break
    return visited, edges


def _format(visited: set[str], edges: list[tuple[str, str, dict]], graph: nx.DiGraph):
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
    """Локальный поиск: якоря из вопроса, обход окрестности, один вызов LLM.

    Refused без вызова модели, если в вопросе есть неизвестный код или нет якорей.
    """
    if _unknown_code_in(question, kb):
        return Answer(text="В базе знаний нет такого кода.", refused=True)

    anchors = _find_anchors(question, kb)
    if not anchors:
        return Answer(text="Вопрос не содержит сущностей из базы знаний.", refused=True)

    visited, edges = _collect(anchors, kb.graph, depth=2)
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


def global_search(question: str, kb: KnowledgeBase, llm: LLMClient) -> Answer:
    """Глобальный поиск: map по сводкам сообществ, reduce по полезным ответам."""
    if not kb.communities:
        return Answer(text="Нет сообществ.", refused=True)

    partials: list[str] = []
    for community in kb.communities:
        try:
            response = llm.chat(
                [{"role": "user", "content": _GLOBAL_MAP_PROMPT.format(
                    question=question, summary=community.summary)}],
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

    try:
        response = llm.chat([{
            "role": "user",
            "content": _GLOBAL_REDUCE_PROMPT.format(
                question=question,
                partials="\n".join(f"- {p}" for p in partials),
            ),
        }])
    except Exception as e:  # noqa: BLE001
        logger.warning("global_search reduce failed: %s", e)
        return Answer(text="", refused=True)

    return Answer(text=_text_of(response).strip(), refused=False)
