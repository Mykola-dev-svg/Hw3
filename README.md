# Автономний LLM-агент інтернет-магазину електроніки (Hw_3)

Багатомодульний AI-агент на базі **LangGraph**, **Gemini 3.5 Flash-Lite**, **Pydantic v2**, **ChromaDB** та **SQLite**, який поєднує ReAct-цикл із захисними механізмами, архітектуру Plan-and-Execute, Agentic RAG, збереження стану та Human-in-the-Loop (HITL) контроль ризикових операцій.

## Структура проєкту

| Файл | Призначення |
|---|---|
| `tools.py` | Доменні інструменти (`check_product`, `calculate_order_total`, `calculate_delivery`, `place_order`) із Pydantic v2 схемами, `field_validator` та стандартизованим JSON-виходом (`{status, data/error}`). |
| `knowledge.py` | Векторна база знань на **ChromaDB** (документи про гарантію, повернення, доставку та оплату) та RAG-інструмент `search_knowledge`. |
| `safety.py` | Захисні механізми виконання: ліміт кроків (`max_steps`), тайм-аут (`timeout_seconds`) і детектор зациклення (`LoopDetector`). |
| `logger.py` | Клас `TrajectoryLogger` для покрокового логування роботи вузлів графа у `trajectory.json` (з `timestamp`, `tool_calls`, `duration_ms` та загальними метриками). |
| `agent.py` | ReAct-агент (`create_safe_agent`) із циклом `agent -> tools -> formatter`, Structured Output (`AgentResponse`), захистом та демонстраціями `max_steps`, `timeout` і `LoopDetector` через `MockBrokenLLM`. |
| `plan_execute.py` | Оркестратор **Plan-and-Execute** (`planner -> executor -> replanner`) зі structured outputs (`Plan`, `ReplanDecision`), вкладеним ReAct-агентом у `executor_node`, збереженням стану через `SqliteSaver` (`agent_state.db`) та інспекцією через `get_state()`. |
| `hitl.py` | **Human-in-the-Loop** граф для ризикової операції `place_order` із зупинкою `interrupt_before=["execute_order"]` та демонстрацією обох сценаріїв: `APPROVE` і `REJECT`. |
| `test_agent.py` | Набір із 12 автотестів `pytest`: валідація Pydantic v2 схем, перевірка JSON-відповідей інструментів та офлайн-тест ReAct-циклу (Mock LLM). |
| `requirements.txt` | Список залежностей проєкту. |

*Службові артефакти, що генеруються під час запуску:* `trajectory.json`, `agent_state.db`, `chroma_db/`.

## Встановлення та запуск

### 1. Підготовка середовища (PowerShell / Windows)
```
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Задайте ключ API Gemini:
```
$env:GOOGLE_API_KEY="ваш_API_ключ"
```

### 2. Запуск модулів

```
# ReAct-агент + захисні механізми + генерація trajectory.json
python -u agent.py

# Human-in-the-Loop (сценарії APPROVE та REJECT)
python -u hitl.py

# Plan-and-Execute + SqliteSaver + get_state()
python -u plan_execute.py

# Автотести (pytest)
pytest -v
```

## Результати перевірок

### 1. ReAct-агент (`agent.py`)
* **Штатний запуск:** успішно сформовано Structured Output (`confidence: 1.0`, `sources: ['check_product', 'calculate_order_total', 'calculate_delivery']`).
* **Логування:** траєкторію збережено у `trajectory.json` (5 кроків).
* **`MAX_STEPS`:** зупинка при досягненні ліміту (2 кроки).
* **`TIMEOUT`:** зупинка при перевищенні тайм-ауту (`0.2 сек`, фактично `0.27 сек`).
* **`LOOP DETECTOR`:** зупинка при 3 повторних однакових викликах `check_product`.

### 2. Human-in-the-Loop (`hitl.py`)
* Зупинка графа перед вузлом `('execute_order',)` із параметрами замовлення (`ноутбук`, `1 шт.`, `Львів`, `32000`).
* **APPROVE:** `{"status": "ok", "data": {"order_status": "confirmed", "product": "ноутбук", "quantity": 1, "city": "Львів", "total_cost_uah": 32000.0}}`.
* **REJECT:** `Операцію оформлення замовлення ВІДХИЛЕНО оператором.`

### 3. Plan-and-Execute та персистентність (`plan_execute.py`)
* Успішно виконано цикл `planner -> executor -> replanner` із завершенням `action = finish`.
* Підсумкова відповідь врахувала вартість товару зі знижкою 10% (`1530 грн`), доставку у Львів (`120 грн`, Нова Пошта, 1–3 робочі дні) та загальну суму (`1650 грн`).

### 4. Автотести (`pytest -v`)
* Усі **12/12 тестів PASSED** (`100%`): валідація `ProductInput`, `OrderTotalInput`, `DeliveryInput`, `PlaceOrderInput`, перевірка інструментів `check_product`, `calculate_order_total`, `calculate_delivery`, `place_order` та офлайн-перевірка ReAct-циклу (`test_react_cycle_offline`).

