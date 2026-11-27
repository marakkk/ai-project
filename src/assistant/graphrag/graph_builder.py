"""Сборка графа знаний из результатов извлечения. Требование FR-2."""

import networkx as nx

from assistant.infra.schemas import ExtractionResult


def build_graph(results: list[ExtractionResult]) -> nx.DiGraph:
    """Объединяет результаты по всем чанкам в один направленный граф.

    Узел: идентификатор `Entity.node_id`, атрибуты `type`, `name`, `sources` (список chunk_id).
    Ребро: атрибуты `type`, `weight` (число разных чанков, где связь найдена), `sources`.
    Связи, не соответствующие схеме (`Relation.matches_schema`), отбрасываются. Если между двумя
    деталями есть `REPLACED_BY` в обе стороны, остаётся связь с большим весом, при равенстве
    отбрасываются обе. Число таких конфликтов записывается в `graph.graph["conflicts"]`.
    """
    graph = nx.DiGraph()
    graph.graph["conflicts"] = 0

    for result in results:
        chunk_id = result.chunk_id

        for entity in result.entities:
            node_id = entity.node_id
            if graph.has_node(node_id):
                sources = graph.nodes[node_id]["sources"]
                if chunk_id not in sources:
                    sources.append(chunk_id)
            else:
                graph.add_node(
                    node_id,
                    type=entity.type,
                    name=entity.name,
                    sources=[chunk_id],
                )

        for relation in result.relations:
            if not relation.matches_schema():
                continue
            src = relation.subject.node_id
            tgt = relation.object.node_id
            if not graph.has_node(src) or not graph.has_node(tgt):
                continue
            if graph.has_edge(src, tgt):
                edge = graph[src][tgt]
                if edge.get("type") == relation.type:
                    if chunk_id not in edge["sources"]:
                        edge["sources"].append(chunk_id)
                        edge["weight"] = len(edge["sources"])
                continue
            graph.add_edge(
                src, tgt,
                type=relation.type,
                weight=1,
                sources=[chunk_id],
            )

    conflicts = 0
    to_remove: set[tuple[str, str]] = set()
    seen_pairs: set[frozenset[str]] = set()

    for u, v, data in list(graph.edges(data=True)):
        if data.get("type") != "REPLACED_BY":
            continue
        if not graph.has_edge(v, u):
            continue
        back = graph[v][u]
        if back.get("type") != "REPLACED_BY":
            continue

        pair = frozenset((u, v))
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        conflicts += 1

        w_fwd = data.get("weight", 1)
        w_rev = back.get("weight", 1)
        if w_fwd > w_rev:
            to_remove.add((v, u))
        elif w_rev > w_fwd:
            to_remove.add((u, v))
        else:
            to_remove.add((u, v))
            to_remove.add((v, u))

    for edge in to_remove:
        if graph.has_edge(*edge):
            graph.remove_edge(*edge)

    graph.graph["conflicts"] = conflicts
    return graph
