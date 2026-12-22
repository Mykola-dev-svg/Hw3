"""Доменні інструменти інтернет-магазину електроніки з Pydantic v2 валідацією та JSON-виходом."""

import json
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field, field_validator

# Каталог товарів магазину
PRODUCTS = {
    "мишка": {"price": 850.0, "stock": 20},
    "ноутбук": {"price": 32000.0, "stock": 5},
    "клавіатура": {"price": 2400.0, "stock": 0},
    "монітор": {"price": 9500.0, "stock": 8},
    "навушники": {"price": 3200.0, "stock": 12},
}

ALLOWED_CITIES = {"київ", "львів", "одеса", "харків", "дніпро"}


def to_json_response(status: str, payload: Any) -> str:
    """Формує стандартний JSON-рядок відповіді інструмента: {status, data/error}."""
    key = "data" if status == "ok" else "error"
    return json.dumps({"status": status, key: payload}, ensure_ascii=False)


def extract_text(content: Any) -> str:
    """Нормалізує відповідь Gemini (рядок або список блоків) у чистий текст."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                parts.append(item.get("text", ""))
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    return str(content)


# Pydantic v2 схеми з Field та field_validator 
class ProductInput(BaseModel):
    product_name: str = Field(..., min_length=2, description="Назва товару (наприклад: мишка, ноутбук)")

    @field_validator("product_name")
    @classmethod
    def clean_product_name(cls, v: str) -> str:
        cleaned = v.strip().lower()
        if not cleaned or cleaned.isdigit():
            raise ValueError("Назва товару має бути непорожнім текстом, а не числом.")
        return cleaned


class OrderTotalInput(BaseModel):
    price: float = Field(..., gt=0, description="Ціна за одиницю товару в грн (> 0)")
    quantity: int = Field(..., gt=0, le=100, description="Кількість товару (1–100)")
    discount_percent: float = Field(default=0.0, ge=0, le=90, description="Знижка у відсотках (0–90)")

    @field_validator("discount_percent")
    @classmethod
    def round_discount(cls, v: float) -> float:
        return round(v, 2)


class DeliveryInput(BaseModel):
    city: str = Field(..., min_length=2, description="Місто доставки в Україні")
    order_sum: float = Field(..., ge=0, description="Сума замовлення в грн (>= 0)")

    @field_validator("city")
    @classmethod
    def validate_city(cls, v: str) -> str:
        cleaned = v.strip()
        if cleaned.lower() not in ALLOWED_CITIES:
            raise ValueError(f"Доставка доступна лише у міста: {', '.join(sorted(ALLOWED_CITIES))}.")
        return cleaned


class PlaceOrderInput(BaseModel):
    product_name: str = Field(..., min_length=2, description="Назва товару для замовлення")
    quantity: int = Field(..., gt=0, le=50, description="Кількість одиниць (1–50)")
    city: str = Field(..., min_length=2, description="Місто доставки")
    total_cost: float = Field(..., gt=0, description="Загальна сума замовлення в грн (> 0)")

    @field_validator("product_name", "city")
    @classmethod
    def strip_text(cls, v: str) -> str:
        cleaned = v.strip()
        if not cleaned:
            raise ValueError("Поле не може бути порожнім.")
        return cleaned


#  Доменні інструменти 
@tool(args_schema=ProductInput)
def check_product(product_name: str) -> str:
    """Перевірити ціну та наявність товару на складі інтернет-магазину."""
    try:
        key = product_name.strip().lower()
        item = PRODUCTS.get(key)
        if not item:
            return to_json_response(
                "error",
                f"Товар '{product_name}' не знайдено. Доступні: {', '.join(PRODUCTS.keys())}.",
            )
        return to_json_response(
            "ok",
            {
                "product": key,
                "price_uah": item["price"],
                "stock": item["stock"],
                "available": item["stock"] > 0,
            },
        )
    except Exception as e:
        return to_json_response("error", str(e))


@tool(args_schema=OrderTotalInput)
def calculate_order_total(price: float, quantity: int, discount_percent: float = 0.0) -> str:
    """Обчислити вартість замовлення з урахуванням кількості та знижки."""
    try:
        subtotal = round(price * quantity, 2)
        total = round(subtotal * (1 - discount_percent / 100.0), 2)
        return to_json_response(
            "ok",
            {
                "price_uah": price,
                "quantity": quantity,
                "discount_percent": discount_percent,
                "subtotal_uah": subtotal,
                "total_uah": total,
            },
        )
    except Exception as e:
        return to_json_response("error", str(e))


@tool(args_schema=DeliveryInput)
def calculate_delivery(city: str, order_sum: float) -> str:
    """Розрахувати вартість доставки залежно від міста та суми замовлення."""
    try:
        if order_sum >= 2000:
            cost = 0.0
            note = "Безкоштовна доставка (сума замовлення >= 2000 грн)"
        else:
            cost = 80.0 if city.strip().lower() == "київ" else 120.0
            note = "Стандартний тариф доставки"
        return to_json_response(
            "ok",
            {"city": city, "order_sum_uah": order_sum, "delivery_cost_uah": cost, "note": note},
        )
    except Exception as e:
        return to_json_response("error", str(e))


@tool(args_schema=PlaceOrderInput)
def place_order(product_name: str, quantity: int, city: str, total_cost: float) -> str:
    """Оформити замовлення та списати оплату (РИЗИКОВА ДІЯ — потребує підтвердження людини)."""
    try:
        return to_json_response(
            "ok",
            {
                "order_status": "confirmed",
                "product": product_name,
                "quantity": quantity,
                "city": city,
                "total_cost_uah": total_cost,
            },
        )
    except Exception as e:
        return to_json_response("error", str(e))