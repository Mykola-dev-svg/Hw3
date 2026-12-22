import operator
import time
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel, Field

from logger import TrajectoryLogger
from safety import LoopDetector, check_execution_limits
from tools import calculate_delivery, calculate_order_total, check_product
from knowledge import search_knowledge

# Pydantic-модель для Structured  
def extract_text(content) -> str:
    """Перетворює відповідь Gemini у str."""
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

class AgentResponse(BaseModel):
    """Фінальна відповідь агента."""
    answer: str = Field(description="Зрозуміла відповідь клієнту українською мовою")
    confidence: float = Field(description="Впевненість у відповіді від 0.0 до 1.0")
    sources: list[str] = Field(description="Список використаних інструментів (tools)")


#  Стан графа 
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    step_count: int
    stopped_by_safety: bool
    final_output: dict


tools = [check_product, calculate_order_total, calculate_delivery, search_knowledge]

SYSTEM_PROMPT = (
    "Ти — консультант інтернет-магазину електроніки. "
    "Для перевірки цін, наявності, розрахунку знижок та вартості доставки "
    "ЗАВЖДИ використовуй доступні інструменти (tools). Відповідай українською мовою."
)


#  Створення графа з захистом і логуванням 
def create_safe_agent(
    llm_model,
    structured_model=None,
    max_steps: int = 10,
    timeout_seconds: float = 120.0,
    max_repeats: int = 3,
):
    """Створює LangGraph агента з max_steps, timeout, LoopDetector, TrajectoryLogger та Structured Output."""
    logger = TrajectoryLogger()
    detector = LoopDetector(max_repeats=max_repeats)
    start_time = time.monotonic()
    tool_node = ToolNode(tools)

    def agent_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        step = state.get("step_count", 0)
        last_input = state["messages"][-1].content

        # Перевірка max_steps та timeout
        limit_error = check_execution_limits(step, max_steps, start_time, timeout_seconds)
        if limit_error:
            msg = AIMessage(content=limit_error)
            logger.log_step(
                step_number=step + 1,
                node_name="agent (safety_stop)",
                input_data=last_input,
                output_data=limit_error,
                duration_ms=int((time.monotonic() - t0) * 1000),
            )
            return {
                "messages": [msg],
                "step_count": step + 1,
                "stopped_by_safety": True,
            }

        # Виклик LLM
        response = llm_model.invoke([SystemMessage(content=SYSTEM_PROMPT)] + state["messages"])

        # Перевірка на зациклення 
        called_tools = []
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tc in response.tool_calls:
                name = tc["name"]
                args = tc["args"]
                called_tools.append({"name": name, "args": args})

                if detector.check(name, args):
                    loop_msg = (
                        f"Виявлено зациклення! Інструмент '{name}' з аргументами {args} "
                        f"Викликано {max_repeats} рази поспіль. Виконання зупинено."
                    )
                    logger.log_step(
                        step_number=step + 1,
                        node_name="agent (loop_stop)",
                        input_data=last_input,
                        output_data=loop_msg,
                        tool_calls=called_tools,
                        duration_ms=int((time.monotonic() - t0) * 1000),
                    )
                    return {
                        "messages": [AIMessage(content=loop_msg)],
                        "step_count": step + 1,
                        "stopped_by_safety": True,
                    }

        logger.log_step(
            step_number=step + 1,
            node_name="agent",
            input_data=last_input,
            output_data=response.content or f"Виклик tools: {[c['name'] for c in called_tools]}",
            tool_calls=called_tools,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )

        return {
            "messages": [response],
            "step_count": step + 1,
            "stopped_by_safety": False,
        }

    def tools_node(state: AgentState) -> dict:
        t0 = time.monotonic()
        step = state.get("step_count", 0)
        result = tool_node.invoke(state)
        tool_output = " | ".join(m.content for m in result["messages"])

        logger.log_step(
            step_number=step,
            node_name="tools",
            input_data=str(state["messages"][-1].tool_calls),
            output_data=tool_output,
            duration_ms=int((time.monotonic() - t0) * 1000),
        )
        return result

    def formatter_node(state: AgentState) -> dict:
        """Формує фінальний Structured Output."""
        used_tools = []
        for msg in state["messages"]:
            if hasattr(msg, "tool_calls") and msg.tool_calls:
                for call in msg.tool_calls:
                    if call["name"] not in used_tools:
                        used_tools.append(call["name"])

        raw_answer = extract_text(state["messages"][-1].content)
        is_stopped = state.get("stopped_by_safety", False)

        if structured_model and not is_stopped:
            prompt = (
                f"Перетвори відповідь консультанта у структурований формат.\n"
                f"Використані інструменти: {used_tools}\n"
                f"Текст відповіді: {raw_answer}"
            )
            structured_data: AgentResponse = structured_model.invoke(prompt)
            structured_data.sources = used_tools
            output_dict = structured_data.model_dump()
        else:
            output_dict = AgentResponse(
                answer=raw_answer,
                confidence=0.3 if is_stopped else 1.0,
                sources=used_tools,
            ).model_dump()

        return {"final_output": output_dict}

    def should_continue(state: AgentState) -> Literal["tools", "formatter"]:
        if state.get("stopped_by_safety"):
            return "formatter"
        last_msg = state["messages"][-1]
        if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
            return "tools"
        return "formatter"

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_node("formatter", formatter_node)

    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue)
    graph.add_edge("tools", "agent")
    graph.add_edge("formatter", END)

    return graph.compile(), logger


# Допоміжний клас для демонстрації зациклення та тайм-ауту 
class MockBrokenLLM:
    def __init__(self, delay_sec: float = 0.0):
        self.delay_sec = delay_sec

    def invoke(self, messages):
        if self.delay_sec > 0:
            time.sleep(self.delay_sec)
        return AIMessage(
            content="",
            tool_calls=[{"name": "check_product", "args": {"product_name": "ноутбук"}, "id": "call_1"}],
        )


#  Демонстрація роботи 
if __name__ == "__main__":
    base_llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",timeout=120,max_retries=5)
    llm_with_tools = base_llm.bind_tools(tools)
    structured_llm = base_llm.with_structured_output(AgentResponse)

    print("=== 1. ШТАТНИЙ ЗАПУСК (ReAct + Structured Output + JSON-лог) ===")
    app1, logger1 = create_safe_agent(llm_with_tools, structured_model=structured_llm)
    res1 = app1.invoke({
        "messages": [HumanMessage(content="Скільки коштують 2 мишки зі знижкою 10% з доставкою у Львів?")],
        "step_count": 0,
    })
    print("Structured Output:", res1["final_output"])
    logger1.save("trajectory.json")

    print("\n=== 2. ДЕМОНСТРАЦІЯ MAX_STEPS ===")
    app2, _ = create_safe_agent(MockBrokenLLM(), max_steps=2, max_repeats=5)
    res2 = app2.invoke({"messages": [HumanMessage(content="Перевір ноутбук")], "step_count": 0})
    print("Результат:", res2["final_output"]["answer"])

    print("\n=== 3. ДЕМОНСТРАЦІЯ TIMEOUT ===")
    app3, _ = create_safe_agent(MockBrokenLLM(delay_sec=0.25), timeout_seconds=0.2)
    res3 = app3.invoke({"messages": [HumanMessage(content="Перевір ноутбук")], "step_count": 0})
    print("Результат:", res3["final_output"]["answer"])

    print("\n=== 4. ДЕМОНСТРАЦІЯ LOOP DETECTOR ===")
    app4, _ = create_safe_agent(MockBrokenLLM(), max_repeats=3)
    res4 = app4.invoke({"messages": [HumanMessage(content="Перевір ноутбук")], "step_count": 0})
    print("Результат:", res4["final_output"]["answer"])