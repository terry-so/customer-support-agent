from datetime import date

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from .orders import lookup_order as find_order
from .rag import build_policy_search_tool


def build_support_agent(model, retriever, orders_by_id, *, customer_id: str, as_of: date):
    @tool
    def lookup_order(order_id: str) -> dict:
        """Look up an order by ID for the signed-in customer."""
        return find_order(orders_by_id, customer_id=customer_id, order_id=order_id, as_of=as_of)

    tools = [build_policy_search_tool(retriever), lookup_order]
    model_with_tools = model.bind_tools(tools)
    instructions = SystemMessage(
        content="You are ABC-Furniture customer support. Use policy search for policy questions "
        "and copy the bracketed filename and PDF page label from the supporting passages "
        "into your answer. Use order lookup "
        "for order facts and ask for the order ID if it is missing. For an order-specific "
        "return, use both tools before deciding and explain any remaining policy conditions. "
        "The return window only describes timing. If the order is unavailable or policy "
        "evidence is insufficient, say so. Recommend human review when discretion is needed. "
        "Speak directly to the customer. For simple questions, use at most three short "
        "sentences. Give the answer, the relevant conditions, and a next step if needed. "
        "Put the policy citation at the end. "
        "Use everyday language and keep tool names, raw fields, and status codes out of the reply. "
        "These tools are read-only. Explain what the customer can do next. Never offer or "
        "claim to change an order, arrange a return, issue a refund, or create a ticket."
    )

    def assistant(state: MessagesState):
        reply = model_with_tools.invoke([instructions, *state["messages"]])
        return {"messages": [reply]}

    builder = StateGraph(MessagesState)
    builder.add_node("assistant", assistant)
    builder.add_node("tools", ToolNode(tools))
    builder.add_edge(START, "assistant")
    builder.add_conditional_edges("assistant", tools_condition)
    builder.add_edge("tools", "assistant")
    return builder.compile().with_config({"recursion_limit": 8})
