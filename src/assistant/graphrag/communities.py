"""Поиск сообществ в графе знаний и их сводки. Требование FR-3."""

import logging
from collections import Counter

import networkx as nx
from networkx.algorithms.community import louvain_communities

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import Community

logger = logging.getLogger(__name__)

_SUMMARY_PROMPT = """Ты — аналитик сервисной службы «ПолярТех».
Ниже кластер графа знаний: узлы, связи и веса (число отчётов/документов).
Составь сводку 3–5 предложений: о чём кластер, какие узлы отказывают чаще
(смотри веса рёбер FAILED), какие замены/поставщики/процедуры важны.
Не выдумывай факты, которых нет в списке. Не более 150 слов.
Частоту отказов бери только из рассчитанной статистики FAILED.
Внешние связи приведены для контекста; не суммируй их повторно.

Узлы:
{nodes}

Связи и веса:
{edges}

Верни только текст сводки.
"""


def _summary_text(response) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    for attr in ("content", "text", "answer"):
        value = getattr(response, attr, None)
        if isinstance(value, str):
            return value
    return ""


def detect_communities(graph: nx.DiGraph) -> list[Community]:
    """Разбивает граф на сообщества алгоритмом Лувена.

    Изолированные узлы образуют отдельные сообщества размера 1.
    `community_id` идут подряд с 0. Пустой граф → пустой список.
    """
    if graph.number_of_nodes() == 0:
        return []

    undirected = nx.Graph()
    undirected.add_nodes_from(graph.nodes)
    for u, v, data in graph.edges(data=True):
        weight = data.get("weight", 1)
        if undirected.has_edge(u, v):
            undirected[u][v]["weight"] += weight
        else:
            undirected.add_edge(u, v, weight=weight)

    isolates = [n for n in undirected.nodes if undirected.degree(n) == 0]
    iso_set = set(isolates)
    connected = undirected.subgraph([n for n in undirected.nodes if n not in iso_set])

    partitions: list[list[str]] = []
    if connected.number_of_nodes() > 0:
        try:
            partitions = [
                sorted(c)
                for c in louvain_communities(connected, weight="weight", seed=42)
            ]
        except Exception as e:  # noqa: BLE001
            logger.warning("Louvain failed, fallback to components: %s", e)
            partitions = [sorted(c) for c in nx.connected_components(connected)]

    partitions.extend([[n] for n in isolates])
    return [Community(community_id=i, nodes=nodes)
            for i, nodes in enumerate(partitions)]


def summarize_community(
    community: Community, graph: nx.DiGraph, llm: LLMClient,
) -> str:
    """Строит текстовую сводку одного сообщества.

    Статистика (веса связей) считается кодом и передаётся модели.
    При ошибке модели возвращает пустую строку.
    """
    nodes = [n for n in community.nodes if graph.has_node(n)]
    if not nodes:
        return ""
    node_set = set(nodes)

    node_lines = []
    for n in nodes:
        attrs = graph.nodes[n]
        node_lines.append(f"- {n} ({attrs.get('type', '?')})")
    node_text = "\n".join(node_lines)

    edge_lines: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    edge_iter = sorted(
        (
            (u, v, data)
            for u, v, data in graph.edges(data=True)
            if u in node_set or v in node_set
        ),
        key=lambda t: -t[2].get("weight", 0),
    )
    for u, v, data in edge_iter:
        rtype = data.get("type", "?")
        key = (u, v, rtype)
        if key in seen:
            continue
        seen.add(key)
        weight = data.get("weight", 1)
        edge_lines.append(f"- {u} --{rtype}--> {v} (вес {weight})")
    failures: Counter[str] = Counter()
    for u, v, data in edge_iter:
        if u in node_set and data.get("type") == "FAILED":
            failures[v] += data.get("weight", 1)
    statistics = "; ".join(
        f"{name}: {count}" for name, count in sorted(failures.items())
    ) or "нет зарегистрированных отказов моделей этого сообщества"
    edge_lines.append(
        f"Статистика FAILED только по моделям сообщества: {statistics}. "
        f"Всего: {sum(failures.values())}."
    )
    edge_text = "\n".join(edge_lines)

    try:
        response = llm.chat([
            {"role": "system", "content": "Ты пишешь краткие технические сводки."},
            {"role": "user", "content": _SUMMARY_PROMPT.format(
                nodes=node_text, edges=edge_text)},
        ])
    except Exception as e:  # noqa: BLE001
        logger.warning("summarize_community LLM failed: %s", e)
        return ""

    text = _summary_text(response).strip()
    words = text.split()
    if len(words) > 150:
        text = " ".join(words[:150])
    return text
