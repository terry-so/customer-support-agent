import argparse
import json
import os
from datetime import date
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent import build_support_agent
from src.cli import load_support_resources

from .datasets import DATASETS, EVAL_DIR

DEFAULT_EVAL_MODEL = "openai/gpt-6-luna"


def record_messages(messages):
    tool_trace = []
    model_calls = []
    for message in messages:
        if isinstance(message, AIMessage):
            tool_trace.extend({"event": "call", **call} for call in message.tool_calls)
            model_calls.append({
                "model_id": message.response_metadata.get("model_name"),
                "token_usage": message.usage_metadata,
            })
        elif isinstance(message, ToolMessage):
            tool_trace.append({
                "event": "result",
                "name": message.name,
                "tool_call_id": message.tool_call_id,
                "content": message.content,
                "status": message.status,
            })
    return {"tool_trace": tool_trace, "model_calls": model_calls}


def run_case(case, graph):
    result = {key: case[key] for key in ("case_id", "category", "customer_id", "as_of")}
    result["turns"] = []
    messages = []
    for turn in case["turns"]:
        question = turn["user_message"]
        record = {"user_message": question}
        result["turns"].append(record)
        first_new_message = len(messages) + 1
        started = perf_counter()
        try:
            messages = graph.invoke({"messages": [*messages, HumanMessage(content=question)]})["messages"]
        except Exception as error:
            record["error"] = {"type": type(error).__name__, "message": str(error)}
            record["elapsed_seconds"] = perf_counter() - started
            break
        record["elapsed_seconds"] = perf_counter() - started
        record.update(record_messages(messages[first_new_message:]))
        record["answer"] = messages[-1].content
    return result


def save_results(path, results):
    # Replace the snapshot only after the new JSON is complete.
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
    temporary_path = Path(file.name)
    try:
        with file:
            json.dump(results, file, indent=2, ensure_ascii=False)
            file.write("\n")
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Record support agent evaluation runs.")
    parser.add_argument("--split", choices=DATASETS, default="dev", help="Dataset split (default: dev)")
    parser.add_argument("--case", help="Run one case by ID within the selected split")
    parser.add_argument("--output", type=Path, help="JSON output path (default: evals/results/<split>_results.json)")
    args = parser.parse_args()

    dataset = DATASETS[args.split]
    cases = json.loads(dataset.read_text(encoding="utf-8"))
    if args.case:
        cases = [case for case in cases if case["case_id"] == args.case]
        if not cases:
            parser.error(f"Unknown case in the {args.split} split: {args.case}")
    output = args.output or EVAL_DIR / "results" / f"{args.split}_results.json"

    model_id = os.getenv("OPENROUTER_MODEL", DEFAULT_EVAL_MODEL)
    model, retriever, orders = load_support_resources(model_id)
    results = {"dataset": dataset.name, "model_id": model_id, "cases": []}
    had_error = False
    for case in cases:
        graph = build_support_agent(
            model, retriever, orders,
            customer_id=case["customer_id"], as_of=date.fromisoformat(case["as_of"]),
        )
        result = run_case(case, graph)
        results["cases"].append(result)
        save_results(output, results)
        failed = "error" in result["turns"][-1]
        had_error = had_error or failed
        print(f"{case['case_id']}: {'error' if failed else 'recorded'}")
    print(f"Saved results to {output}")
    return int(had_error)


if __name__ == "__main__":
    raise SystemExit(main())
