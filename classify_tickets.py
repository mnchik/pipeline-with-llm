from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from typing import List, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

try:
    from google import genai
except Exception as e:
    raise RuntimeError(
        "Failed to import google-genai. Install deps: pip install -r requirements.txt"
    ) from e


Category = Literal["Order", "Tech", "Billing"]
Sentiment = Literal["positive", "neutral", "negative", "mixed"]
Urgency = Literal["low", "medium", "high"]


class TicketClassification(BaseModel):
    category: Category = Field(description="Ticket category label.")
    sentiment: Sentiment = Field(description="Emotional tone of the message.")
    urgency: Urgency = Field(description="How urgent the request looks.")
    confidence: float = Field(ge=0.0, le=1.0, description="Model self-reported confidence 0..1.")


@dataclass
class OutputRow:
    id: int
    text: str
    category: Optional[str] = None
    sentiment: Optional[str] = None
    urgency: Optional[str] = None
    confidence: Optional[float] = None
    error: Optional[str] = None


TICKETS: List[dict] = [
    {"id": 1, "text": "Где мой заказ? Уже час жду."},
    {"id": 2, "text": "Приложение не работает после обновления, экран белый."},
    {"id": 3, "text": "Хочу вернуть деньги за последний заказ."},
    {"id": 4, "text": "Спасибо! Всё приехало быстро, очень вкусно."},
    {"id": 5, "text": "Не приходит смс с кодом подтверждения, не могу войти."},
    {"id": 6, "text": "Подскажите, есть ли доставка в район Химки?"},
    {"id": 7, "text": "Оплатил, но заказ не появился. Это баг?"}
]


SYSTEM_INSTRUCTION = """Ты — ассистент службы поддержки. Классифицируй обращения пользователей.

Категории (выбери ровно одну):
- Order: вопросы про заказ, доставку, курьера, статус, комплектацию.
- Tech: технические проблемы приложения/сайта/входа/смс/оплаты/ошибки.
- Billing: деньги, возвраты, списания, цены, оплата, счета.

Тональность (sentiment):
- positive: благодарность, похвала, довольство
- neutral: спокойный запрос без эмоций
- negative: жалоба/злость/раздражение/угроза уйти
- mixed: есть и позитив и негатив одновременно

Срочность (urgency):
- low: не срочно
- medium: обычный уровень
- high: срочно/долго ждёт/требует немедленно/срывается операция оплаты

Верни ответ строго по JSON-схеме, без лишнего текста.
"""


def build_user_prompt(ticket_text: str) -> str:
    return f"""Текст обращения:
\"\"\"{ticket_text}\"\"\"

Верни только JSON-объект с полями: category, sentiment, urgency, confidence.
"""

def is_retryable_error(err: Exception) -> bool:
    """
    Best-effort detection of retryable errors:
    - 429 rate limit / quota
    - 500/503 backend issues
    """
    msg = str(err).lower()
    retry_markers = [
        "429", "resource_exhausted",
        "500", "internal",
        "503", "unavailable",
        "timeout", "timed out", "temporarily"
    ]
    return any(m in msg for m in retry_markers)


def classify_with_gemini(client: "genai.Client", model: str, text: str, retries: int, backoff_base: float) -> TicketClassification:
    prompt = build_user_prompt(text)

    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=[
                    {"role": "user", "parts": [{"text": SYSTEM_INSTRUCTION}]},
                    {"role": "user", "parts": [{"text": prompt}]},
                ],
                config={
                    "response_mime_type": "application/json",
                    "response_json_schema": TicketClassification.model_json_schema(),
                    "temperature": 0.2,
                },
            )

            return TicketClassification.model_validate_json(resp.text)

        except Exception as e:
            last_err = e
            if attempt >= retries or not is_retryable_error(e):
                break
            sleep_s = min(backoff_base * (2 ** attempt), 10.0) + random.random() * 0.25
            print(f"[warn] request failed (attempt {attempt+1}/{retries+1}): {e}. Retrying in {sleep_s:.2f}s...", file=sys.stderr)
            time.sleep(sleep_s)

    raise RuntimeError(f"Gemini request failed after {retries+1} attempts: {last_err}") from last_err


def classify_stub(text: str) -> TicketClassification:
    t = text.lower()
    if any(k in t for k in ["заказ", "курьер", "доставка", "жду", "привез", "приехал"]):
        cat = "Order"
    elif any(k in t for k in ["прилож", "вылет", "смс", "код", "войти", "баг", "ошиб"]):
        cat = "Tech"
    else:
        cat = "Billing" if any(k in t for k in ["деньг", "верни", "возврат", "оплат", "списан", "цен"] ) else "Order"

    if any(k in t for k in ["спасибо", "класс", "вкусно", "лучшие"]):
        sentiment = "positive"
    elif any(k in t for k in ["ужас", "верните", "не работает", "бесит", "конский", "никто", "невозможно"]):
        sentiment = "negative"
    else:
        sentiment = "neutral"

    urgency = "high" if any(k in t for k in ["срочно", "немедленно", "3 час", "час", "не могу"] ) else "medium"
    return TicketClassification(category=cat, sentiment=sentiment, urgency=urgency, confidence=0.51)

def save_json(rows: List[OutputRow], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([asdict(r) for r in rows], f, ensure_ascii=False, indent=2)


def save_csv(rows: List[OutputRow], path: str) -> None:
    fieldnames = ["id", "text", "category", "sentiment", "urgency", "confidence", "error"]
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def main() -> int:
    parser = argparse.ArgumentParser(description="Classify user tickets with Gemini (structured output).")
    parser.add_argument("--out", default="results.json", help="Output file path (default: results.json)")
    parser.add_argument("--format", choices=["json", "csv"], default="json", help="Output format")
    parser.add_argument("--model", default="gemini-2.5-flash", help="Gemini model name")
    parser.add_argument("--retries", type=int, default=2, help="Retries per ticket on retryable errors")
    parser.add_argument("--backoff-base", type=float, default=1.0, help="Base seconds for exponential backoff")
    parser.add_argument("--dry-run", action="store_true", help="Don't call LLM; use heuristic stub")
    args = parser.parse_args()

    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    if not args.dry_run and not api_key:
        print("Missing GEMINI_API_KEY (or GOOGLE_API_KEY). Set it in env or .env. See README.", file=sys.stderr)
        return 2

    client = None
    if not args.dry_run:
        client = genai.Client()

    out_rows: List[OutputRow] = []

    for t in TICKETS:
        row = OutputRow(id=int(t["id"]), text=str(t["text"]))
        try:
            if args.dry_run:
                result = classify_stub(row.text)
            else:
                assert client is not None
                result = classify_with_gemini(
                    client=client,
                    model=args.model,
                    text=row.text,
                    retries=args.retries,
                    backoff_base=args.backoff_base,
                )
            row.category = result.category
            row.sentiment = result.sentiment
            row.urgency = result.urgency
            row.confidence = float(result.confidence)
        except Exception as e:
            row.error = str(e)

        out_rows.append(row)

    if args.format == "json":
        save_json(out_rows, args.out)
    else:
        save_csv(out_rows, args.out)

    ok = sum(1 for r in out_rows if not r.error)
    print(f"Done. {ok}/{len(out_rows)} classified. Output: {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
