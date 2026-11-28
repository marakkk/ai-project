"""Извлечение сущностей и связей из чанка документа. Требование FR-1."""

import importlib
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from assistant.infra.llm import LLMClient
from assistant.infra.schemas import (
    ENTITY_TYPES,
    EXTRACTION_SCHEMA,
    Chunk,
    Entity,
    ExtractionResult,
    Relation,
)

logger = logging.getLogger(__name__)

CODE_TYPES = {"ErrorCode", "Model", "Part", "Procedure"}
NAME_TYPES = {"Component", "Supplier", "ProductLine"}

# Кириллические гомоглифы → латиница (для распознавания «Е-17» как «E-17»)
_CYR_TO_LAT = str.maketrans(
    "АВЕКМНОРСТУХаеорсух",
    "ABEKMHOPCTYXaeopcyx",
)

_PREFIX_RE = re.compile(r"^(ооо|оао|зао|пао|ао|ип)\s+", re.IGNORECASE)
_CODE_RE = re.compile(r"^([A-ZА-Я]+)[\s\-_]*(\d+[A-Z]?)$")
_QUOTES = '«»"\'()[]'

_SYSTEM_PROMPT = (
    "Ты — эксперт по извлечению сущностей и связей из документов сервисной "
    "службы «ПолярТех» (холодильное оборудование).\n\n"
    "Верни СТРОГО JSON по схеме (entities + relations).\n"
    "Типы сущностей: " + ", ".join(ENTITY_TYPES) + ".\n"
    "Правила: имена — точные строки из текста; не выдумывай коды, которых "
    "нет в тексте; коды деталей и моделей — в каноническом виде."
)


def _norm_code(s: str) -> str:
    """Сжатая форма кода для сравнения «на равенство» (без разделителей)."""
    return re.sub(r"[^A-Za-z0-9]", "", s.translate(_CYR_TO_LAT)).upper()


def _canon_for_match(s: str) -> str:
    """Форма для substring-сравнения: сохраняет разделители как пробелы."""
    s = s.translate(_CYR_TO_LAT).lower()
    s = re.sub(r"[\s\-_]+", " ", s)
    return s


def _canonicalize_code(name: str) -> str:
    n = name.strip().upper()
    m = _CODE_RE.match(n)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return n


def _strip_wrappers(s: str) -> str:
    s = s.strip().lower()
    s = _PREFIX_RE.sub("", s)
    s = s.strip(_QUOTES + " ")
    return s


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
        v = json.loads(text)
        if isinstance(v, dict):
            return v
    except json.JSONDecodeError:
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            v = json.loads(m.group(1))
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            pass
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        try:
            v = json.loads(text[start:end + 1])
            if isinstance(v, dict):
                return v
        except json.JSONDecodeError:
            pass
    return None


def _valid_extraction(data: dict) -> bool:
    """True только если структура похожа на ожидаемую (иначе — retry)."""
    if not isinstance(data, dict):
        return False
    ents = data.get("entities")
    rels = data.get("relations")
    if not isinstance(ents, list) or not isinstance(rels, list):
        return False
    for ent in ents:
        if not isinstance(ent, dict):
            return False
        if not isinstance(ent.get("type"), str) or not isinstance(ent.get("name"), str):
            return False
    for rel in rels:
        if not isinstance(rel, dict):
            return False
        for key in ("subject_type", "subject", "type", "object_type", "object"):
            if not isinstance(rel.get(key), str):
                return False
    return True


@lru_cache(maxsize=1)
def _vocabulary() -> dict[str, set[str]]:
    """Канонические имена. Источник: модуль infra или data/*.json."""
    for mod_name in ("assistant.infra.vocabulary", "assistant.infra.data"):
        try:
            mod = importlib.import_module(mod_name)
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
                return {k: set(v) for k, v in json.loads(path.read_text(encoding="utf-8")).items()}
            except (OSError, ValueError):
                pass

    return {
        "ProductLine": {"Арктика", "Бриз", "Гольфстрим"},
        "Component": {"пусковое реле", "датчик температуры"},
        "Supplier": {"ХолодКомплект"},
    }


def _match_name(name: str, allowed: set[str]) -> str | None:
    target = _strip_wrappers(name)
    if not target:
        return None
    for canon in allowed:
        if _strip_wrappers(canon) == target:
            return canon
    return None


def _canonical_entity(etype: str, name: str, chunk_canon: str) -> Entity | None:
    if etype in CODE_TYPES:
        canonical = _canonicalize_code(name)
        if _canon_for_match(canonical) and _canon_for_match(canonical) in chunk_canon:
            return Entity(type=etype, name=canonical)
        return None
    if etype in NAME_TYPES:
        match = _match_name(name, _vocabulary().get(etype, set()))
        return Entity(type=etype, name=match) if match else None
    return None


def extract_chunk(chunk: Chunk, llm: LLMClient) -> ExtractionResult:
    """Извлекает сущности и связи из одного чанка.

    Один вызов модели с EXTRACTION_SCHEMA; при битом JSON или неправильной
    структуре — ровно один ретрай. Коды проверяются по тексту чанка,
    названия — по словарю (точное совпадение после снятия обёрток).
    """
    text = chunk.text or ""
    if not text.strip():
        return ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, dropped=0)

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
        parsed = _extract_json(_text_of(response))
        if parsed is None or not _valid_extraction(parsed):
            continue
        data = parsed
        break

    if data is None:
        return ExtractionResult(chunk_id=chunk.chunk_id, doc_id=chunk.doc_id, dropped=0)

    chunk_canon = _canon_for_match(text)
    dropped = 0

    entities: list[Entity] = []
    by_id: dict[str, Entity] = {}

    for raw in data.get("entities") or []:
        if not isinstance(raw, dict):
            dropped += 1
            continue
        etype = str(raw.get("type", "")).strip()
        name = str(raw.get("name", "")).strip()
        if not etype or not name:
            dropped += 1
            continue
        entity = _canonical_entity(etype, name, chunk_canon)
        if entity is None:
            dropped += 1
            continue
        if entity.node_id in by_id:
            continue
        entities.append(entity)
        by_id[entity.node_id] = entity

    relations: list[Relation] = []
    for raw in data.get("relations") or []:
        if not isinstance(raw, dict):
            dropped += 1
            continue
        subj = _canonical_entity(
            str(raw.get("subject_type", "")).strip(),
            str(raw.get("subject", "")).strip(),
            chunk_canon,
        )
        obj = _canonical_entity(
            str(raw.get("object_type", "")).strip(),
            str(raw.get("object", "")).strip(),
            chunk_canon,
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
