"""Human-in-the-Loop (HITL) для ризикового інструмента place_order через interrupt_before."""

import operator
import sqlite3
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AIMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from tools import extract_text, place_order


class HITLState(TypedDict):
    messages: Annotated[list, operator.add]
    pending_args: dict
    approved: bool | None
    result: str


def build_hitl_graph(llm_with_order_tool, checkpointer):
    """Будує LangGraph із зупинкою interrupt_before на вузлі execute_order."""

    def prepare_order_node(state: HITLState) -> dict:
        """LLM готує аргументи замовлення до зупинки для перевірки людиною."""
        response = llm_with_order_tool.invoke(state["messages"])
        if hasattr(response, "tool_calls") and response.tool_calls:
            args = dict(response.tool_calls[0]["args"])
            return {
                "pending_args": args,
                "messages": [AIMessage(content=f"Підготовлено замовлення для підтвердження: {args}")],
            }
        return {"pending_args": {}, "result": extract_text(response.content)}

    def execute_order_node(state: HITLState) -> dict:
        """Виконується ТІЛЬКИ після рішення людини (approve / reject)."""
        if state.get("approved") is False:
            msg = "Операцію оформлення замовлення ВІДХИЛЕНО оператором."
            return {"result": msg, "messages": [AIMessage(content=msg)]}

        args = state.get("pending_args", {})
        tool_output = place_order.invoke(args)
        return {"result": f"APPROVED -> {tool_output}", "messages": [AIMessage(content=tool_output)]}

    def route_after_prepare(state: HITLState) -> Literal["execute_order", "__end__"]:
        return "execute_order" if state.get("pending_args") else "__end__"

    graph = StateGraph(HITLState)
    graph.add_node("prepare_order", prepare_order_node)
    graph.add_node("execute_order", execute_order_node)
    graph.add_edge(START, "prepare_order")
    graph.add_conditional_edges("prepare_order", route_after_prepare)
    graph.add_edge("execute_order", END)

    return graph.compile(checkpointer=checkpointer, interrupt_before=["execute_order"])


if __name__ == "__main__":
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", timeout=60, max_retries=5)
    llm_order = llm.bind_tools([place_order])
    conn = sqlite3.connect("agent_state.db", check_same_thread=False)
    app = build_hitl_graph(llm_order, SqliteSaver(conn))

    prompt = "Оформи замовлення: ноутбук, 1 шт., доставка у Львів, сума 32000 грн."

    # 1. Демонстрація APPROVE
    cfg_ok = {"configurable": {"thread_id": "hitl-approve-v2"}}
    app.invoke(
        {"messages": [HumanMessage(content=prompt)], "pending_args": {}, "approved": None, "result": ""},
        config=cfg_ok,
    )
    snap_ok = app.get_state(cfg_ok)
    print("\n=== APPROVE: Зупинка перед вузлом:", snap_ok.next, "| args:", snap_ok.values["pending_args"])
    app.update_state(cfg_ok, {"approved": True})
    res_ok = app.invoke(None, config=cfg_ok)
    print("Результат APPROVE:", res_ok["result"])

    # 2. Демонстрація REJECT
    cfg_no = {"configurable": {"thread_id": "hitl-reject-v2"}}
    app.invoke(
        {"messages": [HumanMessage(content=prompt)], "pending_args": {}, "approved": None, "result": ""},
        config=cfg_no,
    )
    snap_no = app.get_state(cfg_no)
    print("\n=== REJECT: Зупинка перед вузлом:", snap_no.next, "| args:", snap_no.values["pending_args"])
    app.update_state(cfg_no, {"approved": False})
    res_no = app.invoke(None, config=cfg_no)
    print("Результат REJECT:", res_no["result"])