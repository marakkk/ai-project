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
    "нет в тексте; коды деталей и моделей — в каноническом виде.\n\n"
    "ОБЯЗАТЕЛЬНО извлекай отношения IS_A между Part и Component, "
    "если в тексте указано название компонента рядом с кодом детали, "
    "например 'P-1042 (пусковое реле)'. В таком случае создавай "
    "Part:P-1042 --IS_A--> Component:пусковое реле.\n"
    "Для руководства модель бери из заголовка или текста фрагмента.\n"
    "Для КАЖДОЙ строки состава узлов вида 'компонент – деталь КОД, "
    "поставщик НАЗВАНИЕ' извлекай Model, Part, Component, Supplier и связи "
    "Model --HAS_PART--> Part, Part --IS_A--> Component, "
    "Part --SUPPLIED_BY--> Supplier. Не пропускай строки списка.\n"
    "Для кодов ошибок извлекай ErrorCode --INDICATES--> Component, "
    "для регламентов ErrorCode --FIXED_BY--> Procedure, если это указано.\n"
    "В relations используй ровно поля subject_type, subject, type, "
    "object_type, object. В subject и object пиши только имя или код, "
    "без префикса типа сущности.\n"
    "Если указана замена детали, извлекай REPLACED_BY между деталями.\n"
    "Извлекай только отношения, подтверждённые текстом."
)

def _norm_code(s: str) -> str:
    """Сжатая форма кода для сравнения «на равенство» (без разделителей)."""
    return re.sub(r"[^A-Za-z0-9]", "", s.translate(_CYR_TO_LAT)).upper()


def _canon_for_match(s: str) -> str:
    """Форма для substring-сравнения: сохраняет разделители как пробелы."""
    s = s.translate(_CYR_TO_LAT).lower()
    s = re.sub(r"[\s\-_]+", " ", s)
    return s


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


def _normalize_type(etype: str) -> str | None:
    """Приводит тип к канону ENTITY_TYPES (терпит 'part', 'Part ', 'PART')."""
    e = etype.strip().lower().replace(" ", "").replace("_", "")
    mapping = {
        "productline": "ProductLine",
        "model": "Model",
        "component": "Component",
        "part": "Part",
        "errorcode": "ErrorCode",
        "procedure": "Procedure",
        "supplier": "Supplier",
    }
    return mapping.get(e)


def _canonicalize_code(name: str) -> str:
    """Канон кода: кириллица → латиница, upper, ровно один дефис."""
    n = name.strip().translate(_CYR_TO_LAT).upper()
    if len(re.findall(r"[-–—]", n)) > 1:
        return n
    compact = re.sub(r"[\s_–—-]+", "", n)
    m = re.fullmatch(r"([A-Z]+)([0-9]+[A-Z]?)", compact)
    if m:
        return f"{m.group(1)}-{m.group(2)}"
    return n



def _canonical_entity(etype: str, name: str, chunk_canon: str) -> Entity | None:
    etype_norm = _normalize_type(etype)
    if etype_norm is None:
        return None
    if etype_norm in CODE_TYPES:
        canonical = _canonicalize_code(name)
        if not re.fullmatch(r"[A-Z]+-[0-9]+[A-Z]?", canonical):
            return None
        prefix = canonical.split("-", 1)[0]
        expected = {"Part": "P", "ErrorCode": "E", "Procedure": "SP"}
        if etype_norm in expected and prefix != expected[etype_norm]:
            return None
        if etype_norm == "Model" and prefix in expected.values():
            return None
        prefix, number = _canon_for_match(canonical).split(" ", 1)
        pattern = rf"(?<!\w){re.escape(prefix)} ?{re.escape(number)}(?!\w)"
        if re.search(pattern, chunk_canon):
            return Entity(type=etype_norm, name=canonical)
        return None
    if etype_norm in NAME_TYPES:
        match = _match_name(name, _vocabulary().get(etype_norm, set()))
        return Entity(type=etype_norm, name=match) if match else None
    return None

_REPLACEMENT_RE = re.compile(
    r"\bдеталь\s+(P[-–—]\d+[A-Z]?)\s*(?:\([^()]*\)\s*)?"
    r"снята\s+с\s+производства\.\s*"
    r"вместо\s+не[её]\s+устанавливается\s+деталь\s+(P[-–—]\d+[A-Z]?)\b",
    re.IGNORECASE,
)


def _explicit_replacements(text: str) -> set[tuple[str, str]]:
    return {
        (old.upper().replace("–", "-").replace("—", "-"),
         new.upper().replace("–", "-").replace("—", "-"))
        for old, new in _REPLACEMENT_RE.findall(text)
        if old.upper() != new.upper()
    }


# Explicit statements in structured source documents, not inferred failures.
_MODEL_CODE = r"([A-ZА-Я]{2,5}[ \t_-]*[0-9]+[A-Z]?)(?!\w)"


def _document_relations(chunk: Chunk) -> list[Relation]:
    text = chunk.text
    canon = _canon_for_match(text)
    candidates = []
    if chunk.doc_id.startswith("report_"):
        model = re.search(r"(?im)^Оборудование:[^\n]*?\b" + _MODEL_CODE, text)
        failed = re.search(r"(?i)Диагностика показала отказ узла:\s*([^.!?\n]+)", text)
        if model and failed:
            candidates.append(("Model", model[1], "FAILED", "Component", failed[1]))
    elif chunk.doc_id.startswith("procedure_"):
        for match in re.finditer(
            r"Регламент\s+(SP-\d+)\s+применяется при ошибке\s+([EЕ]-\d+)\b",
            text, re.IGNORECASE,
        ):
            candidates.append(("ErrorCode", match[2], "FIXED_BY", "Procedure", match[1]))
    elif chunk.doc_id.startswith("manual_"):
        for match in re.finditer(
            _MODEL_CODE + r'\s+входит в линейку\s+[«"]([^»"\n]+)[»"]',
            text, re.IGNORECASE,
        ):
            candidates.append(("Model", match[1], "BELONGS_TO", "ProductLine", match[2]))
    relations = []
    for st, sn, kind, ot, on in candidates:
        subject = _canonical_entity(st, sn, canon)
        obj = _canonical_entity(ot, on, canon)
        if subject is not None and obj is not None:
            relation = Relation(subject, kind, obj)
            if relation.matches_schema():
                relations.append(relation)
    return relations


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
            response = llm.chat(messages, json_schema=EXTRACTION_SCHEMA, max_tokens=4096)
        except Exception as e:  # noqa: BLE001
            logger.warning("extract_chunk LLM failed: %s", e)
            continue
        parsed = _extract_json(_text_of(response))
        if parsed is None or not _valid_extraction(parsed):
            messages = [*messages, {"role": "user", "content": "Верни полный корректный JSON без пояснений."}]
            continue
        data = parsed
        break

    if data is None:
        logger.warning("No valid extraction for %s", chunk.chunk_id)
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

        relation = Relation(
            subj,
            str(raw.get("type", "")).strip(),
            obj,
        )

        if not relation.matches_schema():
            dropped += 1
            continue

        for entity in (subj, obj):
            if entity.node_id not in by_id:
                entities.append(entity)
                by_id[entity.node_id] = entity

        if not any(
            r.subject.node_id == subj.node_id
            and r.type == relation.type
            and r.object.node_id == obj.node_id
            for r in relations
        ):
            relations.append(relation)

    # Correct only validated replacement edges already extracted by the LLM.
    for old, new in sorted(_explicit_replacements(text)):
        subj = _canonical_entity("Part", old, chunk_canon)
        obj = _canonical_entity("Part", new, chunk_canon)
        if subj is None or obj is None or subj.node_id == obj.node_id:
            continue
        replacement = Relation(subj, "REPLACED_BY", obj)
        if not replacement.matches_schema():
            continue
        pair = {subj.node_id, obj.node_id}
        if not any(
            r.type == "REPLACED_BY"
            and {r.subject.node_id, r.object.node_id} == pair
            for r in relations
        ):
            # Repair malformed endpoints only when the explicit text confirms both.
            codes = {_norm_code(old), _norm_code(new)}
            if not any(
                raw.get("type") == "REPLACED_BY"
                and raw.get("subject_type") == raw.get("object_type") == "Part"
                and {_norm_code(raw["subject"]), _norm_code(raw["object"])} == codes
                for raw in data["relations"]
            ):
                continue
        for entity in (subj, obj):
            if entity.node_id not in by_id:
                entities.append(entity)
                by_id[entity.node_id] = entity
        relations = [
            r for r in relations
            if not (
                r.type == "REPLACED_BY"
                and {r.subject.node_id, r.object.node_id} == pair
            )
        ]
        relations.append(replacement)

    for relation in _document_relations(chunk):
        for entity in (relation.subject, relation.object):
            if entity.node_id not in by_id:
                entities.append(entity)
                by_id[entity.node_id] = entity
        if relation not in relations:
            relations.append(relation)

    return ExtractionResult(
        chunk_id=chunk.chunk_id,
        doc_id=chunk.doc_id,
        entities=entities,
        relations=relations,
        dropped=dropped,
    )
