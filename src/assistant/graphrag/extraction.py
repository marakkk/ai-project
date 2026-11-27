"""Извлечение сущностей и связей из чанка документа. Требование FR-1."""

import importlib
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES, EXTRACTION_SCHEMA, Chunk, Entity, ExtractionResult, Relation,
)

logger = logging.getLogger(__name__)

CODE_TYPES = {"ErrorCode", "Model", "Part", "Procedure"}
NAME_TYPES = {"Component", "Supplier", "ProductLine"}

_CYR_TO_LAT = str.maketrans(
    "АВЕКМНОРСТУХаеорсух",
    "ABEKMHOPCTYXaeopcyx",
)

_SYSTEM_PROMPT = (
    "Ты — эксперт по извлечению сущностей и связей из документов сервисной "
    "службы «ПолярТех» (холодильное оборудование).\n\n"
    "Верни СТРОГО JSON по схеме (entities + relations).\n"
    "Типы сущностей: " + ", ".join(ENTITY_TYPES) + ".\n"
    "Правила: имена — точные строки из текста; не выдумывай коды, которых "
    "нет в тексте; коды деталей и моделей — в каноническом виде (прописные "
    "латинские буквы, дефис)."
)


def _norm_code(s: str) -> str:
    """Нормализация кода: кириллица→латиница, upper, без разделителей."""
    return re.sub(r"[^A-Za-z0-9]", "", s.translate(_CYR_TO_LAT)).upper()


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


def _extract_json(text: str) -> dict | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = None
    if isinstance(value, dict):
        return value
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            value = json.loads(m.group(1))
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            value = json.loads(text[start:end + 1])
            if isinstance(value, dict):
                return value
        except json.JSONDecodeError:
            pass
    return None


@lru_cache(maxsize=1)
def _vocabulary() -> dict[str, set[str]]:
    """Словарь канонических названий. Источники: модуль infra или data/*.json."""
    for module_name in ("assistant.infra.vocabulary", "assistant.infra.data"):
        try:
            mod = importlib.import_module(module_name)
        except ImportError:
            continue
        for attr in ("load_vocabulary", "VOCABULARY", "NAMES"):
            if hasattr(mod, attr):
                val = getattr(mod, attr)
                if callable(val):
                    val = val()
                try:
                    return {k: set(v) for k, v in dict(val).items()}
                except (TypeError, ValueError):
                    pass

    root = Path(__file__).resolve().parents[3]
    for name in ("vocabulary.json", "names.json", "dictionary.json"):
        path = root / "data" / name
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                return {k: set(v) for k, v in data.items()}
            except (OSError, ValueError):
                pass

    return {
        "ProductLine": {"Арктика", "Бриз", "Гольфстрим"},
        "Component": {"пусковое реле", "датчик температуры"},
        "Supplier": {"ХолодКомплект"},
    }


def _match_name(name: str, allowed: set[str]) -> str | None:
    """Сопоставить имя со словарём (регистр + обёртки типа «ООО ...»)."""
    n = name.strip().lower()
    for canon in allowed:
        if canon.lower() == n:
            return canon
    for canon in allowed:
        c = canon.lower()
        if c in n or n in c:
            return canon
    return None


def _canonical_entity(etype: str, name: str, chunk_norm: str) -> Entity | None:
    if etype in CODE_TYPES:
        canonical = name.strip().upper()
        if _norm_code(canonical) and _norm_code(canonical) in chunk_norm:
            return Entity(type=etype, name=canonical)
        return None
    if etype in NAME_TYPES:
        match = _match_name(name, _vocabulary().get(etype, set()))
        if match is None:
            return None
        return Entity(type=etype, name=match)
    return None


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Извлекает сущности и связи из одного чанка.

    Один вызов модели с `EXTRACTION_SCHEMA`; при битом ответе — один ретрай.
    Коды валидируются по тексту чанка, имена — по словарю. Связи, не прошедшие
    `Relation.matches_schema()`, отбрасываются. Счётчик `dropped` учитывает
    отброшенные сущности и связи.
    """
    text = chunk.text or ""
    if not text.strip():
        return ExtractionResult(
            chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, dropped=0,
        )

    messages = [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {"role": "user", "content": f"Фрагмент документа:\n\n{text}"},
    ]

    data = None
    for _attempt in range(2):
        try:
            response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA)
        except Exception as e:  # noqa: BLE001
            logger.warning("extract_chunk LLM failed: %s", e)
            continue
        data = _extract_json(_text_of(response))
        if data is not None:
            break

    if data is None:
        return ExtractionResult(
            chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, dropped=0,
        )

    chunk_norm = _norm_code(text)
    dropped = 0

    entities: list[Entity] = []
    by_id: dict[str, Entity] = {}

    raw_entities = data.get("entities")
    if not isinstance(raw_entities, list):
        raw_entities = []

    for raw in raw_entities:
        if not isinstance(raw, dict):
            dropped += 1
            continue
        etype = str(raw.get("type", "")).strip()
        name = str(raw.get("name", "")).strip()
        if not etype or not name:
            dropped += 1
            continue
        canonical = _canonical_entity(etype, name, chunk_norm)
        if canonical is None:
            dropped += 1
            continue
        if canonical.node_id in by_id:
            continue
        entities.append(canonical)
        by_id[canonical.node_id] = canonical

    relations: list[Relation] = []
    raw_relations = data.get("relations")
    if not isinstance(raw_relations, list):
        raw_relations = []

    for raw in raw_relations:
        if not isinstance(raw, dict):
            dropped += 1
            continue
        subj = _canonical_entity(
            str(raw.get("subject_type", "")).strip(),
            str(raw.get("subject", "")).strip(),
            chunk_norm,
        )
        obj = _canonical_entity(
            str(raw.get("object_type", "")).strip(),
            str(raw.get("object", "")).strip(),
            chunk_norm,
        )
        if subj is None or obj is None:
            dropped += 1
            continue
        try:
            relation = Relation(subj, str(raw.get("type", "")).strip(), obj)
        except (TypeError, ValueError):
            dropped += 1
            continue
        if not relation.matches_schema():
            dropped += 1
            continue
        relations.append(relation)
        for entity in (subj, obj):
            if entity.node_id not in by_id:
                entities.append(entity)
                by_id[entity.node_id] = entity

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=entities,
        relations=relations,
        dropped=dropped,
    )
