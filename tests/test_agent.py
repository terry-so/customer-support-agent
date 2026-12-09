import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError

from src import cli
from src.agent import build_support_agent


@pytest.fixture
def support_graph():
    path = Path(__file__).resolve().parents[1] / "data" / "orders.json"
    orders = json.loads(path.read_text(encoding="utf-8"))
    orders_by_id = {order["order_id"]: order for order in orders}
    retriever = Mock()
    retriever.invoke.return_value = [
        Document(
            page_content="The voluntary return window is 90 calendar days. Proof of purchase is required.",
            metadata={"source": "ABC-Furniture_Customer_Service_Policies.pdf", "page": 6},
        )
    ]
    model = Mock()
    graph = build_support_agent(
        model, retriever, orders_by_id, customer_id="customer-alice", as_of=date(2026, 12, 8)
    )
    return graph, model


@pytest.mark.parametrize("policy_first", [True, False])
def test_combined_question_records_tool_calls_and_cited_reply(support_graph, policy_first):
    graph, model = support_graph
    calls = [
        {
            "type": "tool_call",
            "name": "search_policies",
            "args": {"query": "voluntary return window"},
            "id": "policy",
        },
        {"type": "tool_call", "name": "lookup_order", "args": {"order_id": "ABC-1001"}, "id": "order"},
    ]
    if not policy_first:
        calls.reverse()
    citation = "[ABC-Furniture_Customer_Service_Policies.pdf, PDF p. 7]"
    final_reply = f"Your Oak side table is within the return window. Bring proof of purchase. {citation}"
    reply_with_tools = model.bind_tools.return_value.invoke
    reply_with_tools.side_effect = [
        AIMessage(content="", tool_calls=[calls[0]]),
        AIMessage(content="", tool_calls=[calls[1]]),
        AIMessage(content=final_reply),
    ]

    question = HumanMessage(content="Can I return the oak side table from order ABC-1001?")
    messages = graph.invoke({"messages": [question]})["messages"]

    tools = {item.name: item for item in model.bind_tools.call_args.args[0]}
    assert set(tools["lookup_order"].args) == {"order_id"}
    assert messages[0].content == question.content
    assert messages[1].tool_calls == [calls[0]]
    assert messages[3].tool_calls == [calls[1]]
    tool_results = {
        message.tool_call_id: message for message in messages if isinstance(message, ToolMessage)
    }
    assert set(tool_results) == {"policy", "order"}
    order = json.loads(tool_results["order"].content)
    assert order["order_id"] == "ABC-1001"
    assert order["delivered_on"] == "2026-09-09"
    assert order["return_window"] == "within_window"
    assert "customer_id" not in order
    assert citation in tool_results["policy"].content
    final_model_input = reply_with_tools.call_args.args[0]
    assert all(result in final_model_input for result in tool_results.values())
    assert messages[-1].content == final_reply


def test_missing_order_id_ends_turn_with_clarification(support_graph):
    graph, model = support_graph
    clarification = "What is your order ID?"
    model.bind_tools.return_value.invoke.return_value = AIMessage(content=clarification)

    messages = graph.invoke({"messages": [HumanMessage(content="Where's my order?")]})["messages"]

    assert len(messages) == 2
    assert messages[-1].content == clarification
    assert not messages[-1].tool_calls


def test_cli_keeps_history_for_one_chat_session(support_graph, monkeypatch, capsys):
    graph, model = support_graph
    build_graph = Mock(return_value=graph)
    question = "Where's my order?"
    clarification = "What is your order ID?"
    reply = "Your oak side table was delivered on 9 September 2026."
    model_invoke = model.bind_tools.return_value.invoke
    model_invoke.side_effect = [
        AIMessage(content=clarification),
        AIMessage(content="", tool_calls=[{
            "name": "lookup_order", "args": {"order_id": "ABC-1001"}, "id": "order"
        }]),
        AIMessage(content=reply),
        AIMessage(content="You're welcome."),
        AIMessage(content=clarification),
    ]
    user_input = Mock(side_effect=[question, "ABC-1001", "Thanks", "exit", question, "exit"])
    monkeypatch.setattr("builtins.input", user_input)
    monkeypatch.setattr(cli, "build_cli_agent", build_graph)
    monkeypatch.setattr(sys, "argv", ["cli", "--customer-id", "customer-alice", "--chat", "--show-tools"])

    cli.main()
    first_chat = capsys.readouterr().out
    build_graph.assert_called_once()
    assert first_chat.splitlines()[0] == clarification
    assert first_chat.count('lookup_order({"order_id": "ABC-1001"})') == 1
    assert reply in first_chat
    second_turn = model_invoke.call_args_list[1].args[0]
    assert [message.content for message in second_turn[1:]] == [question, clarification, "ABC-1001"]

    cli.main()
    assert capsys.readouterr().out.strip() == clarification
    assert [message.content for message in model_invoke.call_args.args[0][1:]] == [question]


def test_cli_answers_once_without_chat(support_graph, monkeypatch, capsys):
    graph, model = support_graph
    model.bind_tools.return_value.invoke.return_value = AIMessage(content="What is your order ID?")
    user_input = Mock(side_effect=["Where's my order?"])
    monkeypatch.setattr("builtins.input", user_input)
    monkeypatch.setattr(cli, "build_cli_agent", Mock(return_value=graph))
    monkeypatch.setattr(sys, "argv", ["cli", "--customer-id", "customer-alice"])

    cli.main()

    user_input.assert_called_once()
    assert capsys.readouterr().out.strip() == "What is your order ID?"


def test_repeated_tool_calls_hit_execution_limit(support_graph):
    graph, model = support_graph
    reply_with_tools = model.bind_tools.return_value.invoke

    def request_order_again(messages):
        return AIMessage(content="", tool_calls=[{
            "name": "lookup_order",
            "args": {"order_id": "ABC-1001"},
            "id": f"order-{reply_with_tools.call_count}",
        }])

    reply_with_tools.side_effect = request_order_again

    with pytest.raises(GraphRecursionError):
        graph.invoke({"messages": [HumanMessage(content="Where's order ABC-1001?")]})
