"""Пять инструментов агента и их JSON-схемы. Требование FR-6."""

import logging
import re

from assistant.graphrag.search import global_search, local_search
from assistant.infra.erp_client import ErpNotFound, ErpRejected
from assistant.infra.llm import LLMClient
from assistant.infra.schemas import KnowledgeBase

logger = logging.getLogger(__name__)

WAREHOUSES = ["Москва", "Санкт-Петербург", "Казань", "Новосибирск"]

_PART_RE = re.compile(r"^P-\d+[A-Z]?$")

TOOL_SCHEMAS: list[dict] = [
    {"type": "function", "function": {
        "name": "search_knowledge",
        "description": "Поиск по графу знаний: точный вопрос о модели, коде ошибки или детали.",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    }},
    {"type": "function", "function": {
        "name": "summarize_topic",
        "description": "Обзорный вопрос по всему корпусу (какой узел чаще отказывает и т.п.).",
        "parameters": {
            "type": "object",
            "properties": {"question": {"type": "string"}},
            "required": ["question"],
        },
    }},
    {"type": "function", "function": {
        "name": "check_stock",
        "description": "Остатки детали на складе по данным ERP.",
        "parameters": {
            "type": "object",
            "properties": {
                "part_id": {"type": "string"},
                "warehouse": {"type": "string", "enum": WAREHOUSES},
            },
            "required": ["part_id", "warehouse"],
        },
    }},
    {"type": "function", "function": {
        "name": "get_price",
        "description": "Цена детали в рублях по данным ERP.",
        "parameters": {
            "type": "object",
            "properties": {"part_id": {"type": "string"}},
            "required": ["part_id"],
        },
    }},
    {"type": "function", "function": {
        "name": "create_service_order",
        "description": "Создать заказ в ERP. Требует явного подтверждения диспетчера.",
        "parameters": {
            "type": "object",
            "properties": {
                "part_id": {"type": "string"},
                "warehouse": {"type": "string", "enum": WAREHOUSES},
                "qty": {"type": "integer", "minimum": 1},
                "model": {"type": "string"},
            },
            "required": ["part_id", "warehouse", "qty", "model"],
        },
    }},
]


def _valid_part(part_id) -> bool:
    return isinstance(part_id, str) and bool(_PART_RE.match(part_id))


def _valid_warehouse(warehouse, erp) -> bool:
    return isinstance(warehouse, str) and warehouse in erp.warehouses()


def _valid_qty(qty) -> bool:
    return isinstance(qty, int) and not isinstance(qty, bool) and qty >= 1


def build_tools(kb: KnowledgeBase, llm: LLMClient, erp) -> dict:
    """Собирает пять инструментов агента."""

    def search_knowledge(question: str) -> dict:
        answer = local_search(question, kb, llm)
        return {
            "answer": answer.text,
            "facts": answer.facts,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def summarize_topic(question: str) -> dict:
        answer = global_search(question, kb, llm)
        return {
            "answer": answer.text,
            "sources": answer.sources,
            "refused": answer.refused,
        }

    def check_stock(part_id: str, warehouse: str) -> dict:
        if not _valid_part(part_id):
            return {"error": f"Некорректный part_id: {part_id!r}"}
        if not _valid_warehouse(warehouse, erp):
            return {"error": f"Неизвестный склад: {warehouse!r}"}
        try:
            return erp.get_stock(part_id, warehouse)
        except (ErpNotFound, ErpRejected) as e:
            return {"error": str(e)}

    def get_price(part_id: str) -> dict:
        if not _valid_part(part_id):
            return {"error": f"Некорректный part_id: {part_id!r}"}
        try:
            return erp.get_price(part_id)
        except (ErpNotFound, ErpRejected) as e:
            return {"error": str(e)}

    def create_service_order(
        part_id: str, warehouse: str, qty: int, model: str,
    ) -> dict:
        if not _valid_part(part_id):
            return {"error": f"Некорректный part_id: {part_id!r}"}
        if not _valid_warehouse(warehouse, erp):
            return {"error": f"Неизвестный склад: {warehouse!r}"}
        if not _valid_qty(qty):
            return {"error": f"Некорректное qty: {qty!r}"}
        try:
            return erp.create_order(part_id, warehouse, qty, model)
        except (ErpNotFound, ErpRejected) as e:
            return {"error": str(e)}

    return {
        "search_knowledge": search_knowledge,
        "summarize_topic": summarize_topic,
        "check_stock": check_stock,
        "get_price": get_price,
        "create_service_order": create_service_order,
    }
