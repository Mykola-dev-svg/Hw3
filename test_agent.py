"""Автотести pytest: валідація Pydantic v2 схем, JSON-відповіді інструментів та базовий ReAct-цикл."""

import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

from tools import (
    DeliveryInput,
    OrderTotalInput,
    PlaceOrderInput,
    ProductInput,
    calculate_delivery,
    calculate_order_total,
    check_product,
    place_order,
)


#  Валідація Pydantic v2 схем (6 тестів) 
def test_product_input_valid():
    assert ProductInput(product_name="  Мишка ").product_name == "мишка"


def test_product_input_invalid_number():
    with pytest.raises(ValidationError):
        ProductInput(product_name="12345")


def test_order_total_valid_discount():
    assert OrderTotalInput(price=1000, quantity=2, discount_percent=12.345).discount_percent == 12.35


def test_order_total_invalid_discount():
    with pytest.raises(ValidationError):
        OrderTotalInput(price=1000, quantity=1, discount_percent=95)


def test_delivery_invalid_city():
    with pytest.raises(ValidationError):
        DeliveryInput(city="Берлін", order_sum=500)


def test_place_order_invalid_quantity():
    with pytest.raises(ValidationError):
        PlaceOrderInput(product_name="ноутбук", quantity=0, city="Київ", total_cost=32000)


# Тести інструментів (JSON {status, data/error})
def test_check_product_found():
    res = json.loads(check_product.invoke({"product_name": "ноутбук"}))
    assert res["status"] == "ok"
    assert res["data"]["price_uah"] == 32000.0


def test_check_product_not_found():
    res = json.loads(check_product.invoke({"product_name": "телевізор"}))
    assert res["status"] == "error"
    assert "не знайдено" in res["error"]


def test_calculate_order_total_tool():
    res = json.loads(calculate_order_total.invoke({"price": 850, "quantity": 2, "discount_percent": 10}))
    assert res["status"] == "ok"
    assert res["data"]["total_uah"] == 1530.0


def test_calculate_delivery_free():
    res = json.loads(calculate_delivery.invoke({"city": "Львів", "order_sum": 2500}))
    assert res["status"] == "ok"
    assert res["data"]["delivery_cost_uah"] == 0.0


def test_place_order_tool():
    res = json.loads(place_order.invoke({"product_name": "мишка", "quantity": 1, "city": "Київ", "total_cost": 850}))
    assert res["status"] == "ok"
    assert res["data"]["order_status"] == "confirmed"


#  Базовий тест ReAct-циклу (Mock LLM, працює офлайн)
class FakeReActLLM:
    def __init__(self):
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        if self.calls == 1:
            return AIMessage(
                content="",
                tool_calls=[{"name": "check_product", "args": {"product_name": "мишка"}, "id": "tc_1"}],
            )
        return AIMessage(content="Мишка коштує 850 грн і є в наявності.")


def test_react_cycle_offline():
    from agent import create_safe_agent

    app, logger = create_safe_agent(FakeReActLLM(), max_steps=5, timeout_seconds=30.0)
    res = app.invoke(
        {"messages": [HumanMessage(content="Скільки коштує мишка?")], "step_count": 0, "stopped_by_safety": False,"final_output": {}}
    )
    assert "850 грн" in res["messages"][-1].content
    assert res["stopped_by_safety"] is False
    assert len(logger.steps) >= 3