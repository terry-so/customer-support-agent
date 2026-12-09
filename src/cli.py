import argparse
import json
import os
from datetime import date
from pathlib import Path

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.errors import GraphRecursionError

from .agent import build_support_agent
from .rag import build_policy_retriever


DEFAULT_MODEL = "openrouter/free"


def print_tool_trace(messages):
    for message in messages:
        if isinstance(message, AIMessage):
            for call in message.tool_calls:
                print(f"{call['name']}({json.dumps(call['args'])})")
        elif isinstance(message, ToolMessage):
            print(f"{message.name} returned:\n{message.content}\n")


def load_support_resources(model_id):
    data_dir = Path(__file__).resolve().parents[1] / "data"
    with (data_dir / "orders.json").open(encoding="utf-8") as file:
        orders_by_id = {order["order_id"]: order for order in json.load(file)}

    model = ChatOpenRouter(model=model_id, temperature=0)
    retriever = build_policy_retriever(data_dir / "policies")
    return model, retriever, orders_by_id


def build_cli_agent(customer_id, as_of):
    model_id = os.getenv("OPENROUTER_MODEL", DEFAULT_MODEL)
    model, retriever, orders_by_id = load_support_resources(model_id)
    return build_support_agent(
        model, retriever, orders_by_id, customer_id=customer_id, as_of=as_of
    )


def main():
    parser = argparse.ArgumentParser(description="Ask the support agent a question.")
    parser.add_argument("--customer-id", required=True, help="Simulated signed-in customer ID")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today(), help="Date in YYYY-MM-DD format")
    parser.add_argument("--show-tools", action="store_true", help="Print tool calls and results")
    parser.add_argument("--chat", action="store_true", help="Keep the conversation going until you type exit")
    args = parser.parse_args()

    graph = None
    messages = []
    while True:
        try:
            question = input("Ask a customer support question: ").strip()
        except EOFError:
            if args.chat:
                return
            raise SystemExit("Please enter a question.") from None

        if args.chat and question.lower() == "exit":
            return
        if not question:
            if args.chat:
                continue
            raise SystemExit("Please enter a question.")

        if graph is None:
            graph = build_cli_agent(args.customer_id, args.as_of)

        previous_count = len(messages)
        try:
            messages = graph.invoke({"messages": [*messages, HumanMessage(content=question)]})["messages"]
        except GraphRecursionError:
            raise SystemExit("The agent reached its execution limit before answering.") from None

        if args.show_tools:
            print_tool_trace(messages[previous_count:])
        print(messages[-1].content)
        if not args.chat:
            return


if __name__ == "__main__":
    main()
