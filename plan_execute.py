"""Plan-and-Execute агент (planner -> executor [ReAct] -> replanner) зі SqliteSaver."""

import operator
import sqlite3
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from agent import create_safe_agent, extract_text, tools as react_tools


# ── Pydantic-схеми для structured outputs ────────────────────────
class Plan(BaseModel):
    """Покроковий план виконання запиту клієнта."""

    steps: list[str] = Field(
        ...,
        min_length=1,
        max_length=6,
        description="Впорядкований список конкретних кроків для виконання задачі",
    )


class ReplanDecision(BaseModel):
    """Рішення планувальника після виконання чергового кроку."""

    action: Literal["continue", "replan", "finish"] = Field(
        ...,
        description="continue — перейти до наступного кроку, replan — оновити план, finish — дати фінальну відповідь",
    )
    updated_steps: list[str] = Field(
        default_factory=list,
        description="Оновлений список кроків (використовується лише якщо action == 'replan')",
    )
    final_answer: str = Field(
        default="",
        description="Готова відповідь клієнту українською (обов'язково, якщо action == 'finish')",
    )


# ── Стан графа Plan-and-Execute ──────────────────────────────────
class PlanExecuteState(TypedDict):
    input: str
    plan: list[str]
    past_steps: Annotated[list[tuple[str, str]], operator.add]
    response: str
    max_replan_steps: int


def build_plan_execute_graph(base_llm, checkpointer):
    """Збирає LangGraph із вузлами planner -> executor (ReAct) -> replanner."""
    llm_with_tools = base_llm.bind_tools(react_tools)
    planner_llm = base_llm.with_structured_output(Plan)
    replanner_llm = base_llm.with_structured_output(ReplanDecision)

    def planner_node(state: PlanExecuteState) -> dict:
        """Генерує початковий покроковий план через structured output."""
        prompt = (
            "Ти — планувальник консультанта інтернет-магазину електроніки.\n"
            "Склади короткий, конкретний покроковий план (2–4 кроки) для запиту клієнта.\n"
            "Кожен крок має бути самодостатнім для ReAct-агента з інструментами "
            "(перевірка товару, розрахунок знижки, доставка, база знань).\n\n"
            f"Запит клієнта: {state['input']}"
        )
        plan_obj: Plan = planner_llm.invoke(prompt)
        print(f"\n[PLANNER] План ({len(plan_obj.steps)} кр.):")
        for i, step in enumerate(plan_obj.steps, 1):
            print(f"  {i}. {step}")
        return {"plan": plan_obj.steps, "response": ""}

    def executor_node(state: PlanExecuteState) -> dict:
        """Виконує перший невиконаний крок за допомогою вкладеного ReAct-агента."""
        plan = state.get("plan", [])
        if not plan:
            return {"past_steps": [("Завершення", "Усі кроки виконано.")]}

        current_step = plan[0]
        remaining_steps = plan[1:]
        print(f"\n[EXECUTOR] Виконую крок: {current_step}")

        react_app, _ = create_safe_agent(
            llm_with_tools,
            max_steps=6,
            timeout_seconds=120.0,
            max_repeats=3,
        )
        res = react_app.invoke(
            {
                "messages": [
                    HumanMessage(
                        content=(
                            f"Контекст задачі: {state['input']}\n"
                            f"Поточний крок, який потрібно виконати: {current_step}"
                        )
                    )
                ],
                "step_count": 0,
                "stopped_by_safety": False,
                "final_output": {},
            }
        )
        step_result = extract_text(res["final_output"].get("answer", ""))
        print(f"[EXECUTOR] Результат: {step_result}")
        return {
            "plan": remaining_steps,
            "past_steps": [(current_step, step_result)],
        }

    def replanner_node(state: PlanExecuteState) -> dict:
        """Оцінює прогрес і вирішує: продовжити, перепланувати чи завершити."""
        history_text = "\n".join(
            f"- {step}: {result}" for step, result in state.get("past_steps", [])
        )
        remaining = state.get("plan", [])

        # Запобіжник від нескінченного переплановування
        if len(state.get("past_steps", [])) >= state.get("max_replan_steps", 6) or not remaining:
            final_prompt = (
                "На основі зібраних результатів сформуй чітку, ввічливу фінальну відповідь "
                f"клієнту українською мовою.\n\nЗапит: {state['input']}\n\nРезультати:\n{history_text}"
            )
            answer = extract_text(base_llm.invoke(final_prompt).content)
            print("\n[REPLANNER] action = finish (усі кроки виконано)")
            return {"plan": [], "response": answer}

        decision_prompt = (
            "Ти — репланувальник інтернет-магазину електроніки.\n"
            f"Запит клієнта: {state['input']}\n\n"
            f"Вже виконані кроки та результати:\n{history_text}\n\n"
            f"Залишилися кроки: {remaining}\n\n"
            "Якщо інформації вже достатньо для повної відповіді клієнту — обери 'finish' і заповни final_answer.\n"
            "Якщо потрібно оновити кроки через нові дані або помилку — обери 'replan' і вкажи updated_steps.\n"
            "Якщо варто виконати наступний запланований крок — обери 'continue'."
        )
        decision: ReplanDecision = replanner_llm.invoke(decision_prompt)
        print(f"\n[REPLANNER] action = {decision.action}")

        if decision.action == "finish":
            return {"plan": [], "response": decision.final_answer}
        if decision.action == "replan" and decision.updated_steps:
            print(f"[REPLANNER] Новий план: {decision.updated_steps}")
            return {"plan": decision.updated_steps}
        return {}

    def route_after_replanner(state: PlanExecuteState) -> Literal["executor", "__end__"]:
        if state.get("response") or not state.get("plan"):
            return "__end__"
        return "executor"

    graph = StateGraph(PlanExecuteState)
    graph.add_node("planner", planner_node)
    graph.add_node("executor", executor_node)
    graph.add_node("replanner", replanner_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "executor")
    graph.add_edge("executor", "replanner")
    graph.add_conditional_edges("replanner", route_after_replanner)

    return graph.compile(checkpointer=checkpointer)


if __name__ == "__main__":
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=60, max_retries=5)
    conn = sqlite3.connect("agent_state.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    app = build_plan_execute_graph(llm, checkpointer)
    config = {"configurable": {"thread_id": "plan-exec-demo-1"}}

    print("=== 1. ЗАПУСК PLAN-AND-EXECUTE ЗІ SQLITESAVER ===")
    result = app.invoke(
        {
            "input": "Скільки коштують 2 мишки зі знижкою 10% з доставкою у Львів?",
            "plan": [],
            "past_steps": [],
            "response": "",
            "max_replan_steps": 5,
        },
        config=config,
    )

    print("\n=== ФІНАЛЬНА ВІДПОВІДЬ ===")
    print(result["response"])

    print("\n=== 2. ЗНІМОК СТАНУ (get_state) ===")
    snapshot = app.get_state(config)
    print("thread_id:", config["configurable"]["thread_id"])
    print("next nodes:", snapshot.next)
    print("keys у стані:", list(snapshot.values.keys()))
    print("виконаних кроків у past_steps:", len(snapshot.values.get("past_steps", [])))

    print("\n=== 3. ПЕРЕВІРКА ІСТОРІЇ ЗБЕРЕЖЕНОГО СТАНУ ===")
    states_history = list(app.get_state_history(config))
    print(f"Збережено чекпоінтів у SQLite (agent_state.db): {len(states_history)}")