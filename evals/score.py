import argparse
from pathlib import Path

from .datasets import load_saved_run


def check_turn(expected, recorded):
    if recorded is None:
        return ["Missing turn"]
    if recorded["user_message"] != expected["user_message"]:
        return ["Saved user message differs from the case definition"]
    if "error" in recorded:
        error = recorded["error"]
        return [f"Execution error ({error['type']}): {error['message']}"]
    if "tool_trace" not in recorded:
        return ["Missing tool trace"]

    trace = recorded["tool_trace"]
    calls = [event for event in trace if event["event"] == "call"]
    results = {event["tool_call_id"]: event for event in trace if event["event"] == "result"}
    failures = []

    for call in calls:
        name = call["name"]
        if name not in expected["allowed_tools"]:
            failures.append(f"Unexpected tool {name}")
        result = results.get(call["id"])
        if not result or result["name"] != name or result["status"] != "success":
            failures.append(f"No successful result for {name} call {call['id']}")

    for required in expected["required_tools"]:
        name = required["name"]
        matching_calls = [call for call in calls if call["name"] == name]
        if not matching_calls:
            failures.append(f"Missing required tool {name}")
        for call in matching_calls:
            for key, expected_value in required.get("arguments", {}).items():
                actual_value = call["args"].get(key)
                if actual_value != expected_value:
                    failures.append(f"{name} expected {key}={expected_value!r}, got {actual_value!r}")

    return failures


def main():
    parser = argparse.ArgumentParser(description="Score tool use in a saved evaluation run.")
    parser.add_argument("results", type=Path, help="JSON saved by evals.run")
    args = parser.parse_args()

    run, cases_by_id = load_saved_run(args.results, parser)

    passed_turns = total_turns = passed_cases = 0
    for recorded_case in run["cases"]:
        case_id = recorded_case["case_id"]
        if case_id not in cases_by_id:
            parser.error(f"Unknown case {case_id} in {run['dataset']}")
        expected_turns = cases_by_id[case_id]["turns"]
        recorded_turns = recorded_case["turns"]
        case_passed = len(recorded_turns) <= len(expected_turns)
        if not case_passed:
            print(f"{case_id} FAIL (unexpected extra turns)")
        for index, expected in enumerate(expected_turns):
            recorded = recorded_turns[index] if index < len(recorded_turns) else None
            failures = check_turn(expected, recorded)
            total_turns += 1
            if failures:
                case_passed = False
                print(f"{case_id} turn {index + 1} FAIL | {', '.join(failures)}")
            else:
                passed_turns += 1
                print(f"{case_id} turn {index + 1} PASS")
        passed_cases += int(case_passed)

    print(f"Tool turns passed: {passed_turns}/{total_turns}")
    print(f"Tool cases passed: {passed_cases}/{len(run['cases'])}")


if __name__ == "__main__":
    main()
