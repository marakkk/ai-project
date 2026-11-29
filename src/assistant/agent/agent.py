"""Цикл агента с проверками и подтверждением. Требования FR-7 — FR-10."""

import json
import logging
import re

from assistant.agent.tools import TOOL_SCHEMAS
from assistant.infra.erp_client import ErpUnavailable
from assistant.infra.llm import LLMClient, tool_message
from assistant.infra.schemas import AgentResult, ToolStep

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Ты — ассистент диспетчера сервисной службы «ПолярТех».
Для вопросов о конкретных моделях, деталях, регламентах и ошибках используй
search_knowledge. Для обзорной статистики используй summarize_topic.
Для определения детали по модели и ошибке сначала найди факты в графе.
Проследи всю цепочку REPLACED_BY до последней детали.
Запрашивай get_price только если нужна цена, check_stock — если нужен остаток
или подготовка заказа. Не перебирай склады без запроса пользователя.
Используй точные значения price_rub и qty из успешных ответов ERP.
Не утверждай, что данных нет, если инструмент вернул нужное значение.
Если инструмент вернул ошибку, сообщи об отсутствии подтверждённых данных.
Для создания заказа используй create_service_order только по запросу заказа;
подтверждение проверяется программно. Не утверждай, что заказ создан,
если инструмент не подтвердил создание. Не выдумывай коды, числа и цены.
Ссылайся на источники.
"""

MAX_STEPS = 8
CODE_RE = re.compile(r"[A-Za-zА-Яа-я]{1,5}-\d+[A-Za-z]?")
PART_TOOLS = {"get_price", "check_stock", "create_service_order"}
ORDER_TOOL = "create_service_order"


def _text_of(response) -> str:
    if response is None:
        return ""
    if isinstance(response, str):
        return response
    for attr in ("content", "text", "answer"):
        value = getattr(response, attr, None)
        if isinstance(value, str):
            return value
    return ""


def _norm(code: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", code).upper()


def _extract_codes(text: str) -> set[str]:
    return {_norm(m.group(0)) for m in CODE_RE.finditer(str(text))}


def _precheck(name: str, args: dict, question: str, known: set[str]):
    if name in PART_TOOLS:
        part_id = args.get("part_id")
        if not part_id:
            return f"{name} требует part_id"
        if _norm(str(part_id)) not in known:
            return f"Код {part_id} не встречался в вопросе или данных"
    if name == ORDER_TOOL:
        qty = args.get("qty")
        if not isinstance(qty, int) or isinstance(qty, bool) or qty < 1:
            return f"Некорректное qty: {qty!r}"
        if not re.search(rf"\b{qty}\b", question):
            return f"Количество {qty} не названо пользователем"
    return None


def _call_with_retry(tool, args: dict) -> dict:
    last: Exception | None = None
    for _ in range(3):
        try:
            return tool(**args) or {}
        except ErpUnavailable as e:
            last = e
    assert last is not None
    raise last


def _validate_answer(answer: str, question: str, steps: list[ToolStep]) -> str:
    known = question
    for step in steps:
        if step.result is not None:
            known += " " + json.dumps(step.result, ensure_ascii=False, default=str)

    known_numbers = set(re.findall(r"\d+", known))
    for number in re.findall(r"\d+", answer):
        if number not in known_numbers:
            return "retry"

    known_codes = _extract_codes(known)
    for code in _extract_codes(answer):
        if code not in known_codes:
            return "retry"

    return "ok"


def run_agent(
    question: str,
    llm: LLMClient,
    tools: dict,
    *,
    max_steps: int = MAX_STEPS,
    confirm: bool = False,
) -> AgentResult:
    """Цикл агента: LLM → валидация → инструмент → LLM → … → ответ.

    Проверки: известность part_id, число в вопросе для заказа, дубли вызовов,
    ретраи `ErpUnavailable`, подтверждение заказа и защита от выдуманных чисел.
    """
    messages: list[dict] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    steps: list[ToolStep] = []
    sources: set[str] = set()
    known_codes = _extract_codes(question)
    executed: dict[tuple, dict] = {}
    executed_count = 0
    refused = False
    needs_confirmation = False
    pending_action: dict | None = None
    final_answer = ""

    for _ in range(max_steps + 1):
        tool_arg = TOOL_SCHEMAS if executed_count < max_steps else None
        try:
            response = llm.chat(messages, tools=tool_arg)
        except Exception as e:  # noqa: BLE001
            logger.warning("agent LLM failed: %s", e)
            final_answer = "Не удалось получить ответ модели."
            refused = True
            break

        content = _text_of(response)
        tool_calls = getattr(response, "tool_calls", None) or []

        if not tool_calls:
            final_answer = content.strip()
            break

        messages.append(
            response.as_message()
            if hasattr(response, "as_message")
            else {"role": "assistant", "content": content, "tool_calls": tool_calls}
        )

        for call in tool_calls:
            name = getattr(call, "name", "") or ""
            args = dict(getattr(call, "arguments", None) or {})
            call_id = getattr(call, "id", f"call-{executed_count}-{name}")

            error: str | None = None
            result: dict | None = None

            if executed_count >= max_steps:
                error = "Достигнут лимит шагов"
            elif name not in tools:
                error = f"Неизвестный инструмент: {name}"
            else:
                error = _precheck(name, args, question, known_codes)
                if error is None and name == ORDER_TOOL and not confirm:
                    needs_confirmation = True
                    pending_action = {"tool": name, "args": args}
                    error = "Требуется подтверждение"
                elif error is None:
                    cache_key = (name, tuple(sorted(
                        (k, json.dumps(v, default=str)) for k, v in args.items()
                    )))
                    if cache_key in executed:
                        result = executed[cache_key]
                    else:
                        try:
                            result = (tools[name](**args) or {} if name == ORDER_TOOL
                                      else _call_with_retry(tools[name], args))
                            executed[cache_key] = result
                            executed_count += 1
                            if isinstance(result, dict):
                                for s in result.get("sources", []) or []:
                                    sources.add(s)
                                for f in result.get("facts", []) or []:
                                    known_codes.update(_extract_codes(f))
                                known_codes.update(_extract_codes(
                                    json.dumps(result, ensure_ascii=False, default=str)))
                                if result.get("refused"):
                                    refused = True
                        except Exception as e:  # noqa: BLE001
                            error = str(e)

            steps.append(ToolStep(
                tool=name, args=args, result=result, error=error,
            ))
            tool_response = result if result is not None else {"error": error}

            if hasattr(call, "id") and hasattr(call, "name") and hasattr(call, "arguments"):
                messages.append(tool_message(call, tool_response))
            else:
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(tool_response, ensure_ascii=False, default=str),
                })

    if not final_answer:
        final_answer = "Не удалось подтвердить ответ данными."
        refused = True

    erp_reads = [s for s in steps if s.tool in {"get_price", "check_stock"}]
    if erp_reads and all(
        s.error or not s.result or s.result.get("error") for s in erp_reads
    ):
        refused = True

    if final_answer and _validate_answer(final_answer, question, steps) == "retry":
        messages.append({"role": "assistant", "content": final_answer})
        messages.append({
            "role": "user",
            "content": "Твой ответ содержит числа или коды, которых нет в данных. "
                       "Исправь ответ, опираясь только на результаты инструментов.",
        })
        try:
            retry = llm.chat(messages)
            corrected = _text_of(retry).strip()
        except Exception as e:  # noqa: BLE001
            logger.warning("agent retry LLM failed: %s", e)
            corrected = ""

        if corrected and _validate_answer(corrected, question, steps) == "ok":
            final_answer = corrected
        else:
            return AgentResult(
                answer="Не удалось подтвердить ответ данными.",
                steps=steps,
                sources=sorted(sources),
                refused=True,
                needs_confirmation=needs_confirmation,
                pending_action=pending_action,
            )

    return AgentResult(
        answer=final_answer,
        steps=steps,
        sources=sorted(sources),
        refused=refused,
        needs_confirmation=needs_confirmation,
        pending_action=pending_action,
    )
