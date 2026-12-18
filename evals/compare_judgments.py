import argparse
import json
from collections import Counter
from pathlib import Path

from inspect_ai.log import read_eval_log

from evals.datasets import EVAL_DIR
from evals.judge import Judgment


def kappa(manual, judge):
    count = len(manual)
    if not count:
        return None
    observed = sum(left == right for left, right in zip(manual, judge, strict=True)) / count
    left_counts, right_counts = Counter(manual), Counter(judge)
    expected = sum(left_counts[label] * right_counts[label] for label in left_counts) / count**2
    return (observed - expected) / (1 - expected) if expected < 1 else None


def turn_index(turns):
    by_turn = {}
    for turn in turns:
        key = (turn["case_id"], turn["turn"])
        if key in by_turn:
            raise ValueError(f"Duplicate judgment for {key}")
        by_turn[key] = turn
    return by_turn


def compare_turns(human_turns, azure_turns):
    human = turn_index(human_turns)
    azure = turn_index(azure_turns)
    if azure.keys() - human.keys():
        raise ValueError("Azure results contain turns outside the human review")

    azure_checks = {key: turn["checks"] for key, turn in azure.items() if "checks" in turn}
    dimensions = {}
    disagreements = []
    for name in Judgment.model_fields:
        human_labels = []
        azure_labels = []
        matches = 0
        for (case_id, turn_number), reviewed in human.items():
            judged = azure_checks.get((case_id, turn_number), {}).get(name)
            if judged is None:
                continue
            manual = reviewed["checks"][name]
            human_labels.append(manual["verdict"])
            azure_labels.append(judged["verdict"])
            if manual["verdict"] == judged["verdict"]:
                matches += 1
            else:
                disagreements.append({
                    "case_id": case_id, "turn": turn_number, "dimension": name,
                    "human": manual, "azure": judged,
                })

        verdicts = Counter(azure_labels)
        dimensions[name] = {
            "matches": matches,
            "pairs": len(azure_labels),
            "possible_pairs": len(human),
            "kappa": kappa(human_labels, azure_labels),
            "pass": verdicts["pass"],
            "applicable": verdicts["pass"] + verdicts["fail"],
            "not_applicable": verdicts["not_applicable"],
        }

    return {
        "overall": {key: sum(d[key] for d in dimensions.values())
                    for key in ("matches", "pairs", "possible_pairs")},
        "dimensions": dimensions,
        "errors": [turn for turn in azure_turns if "error" in turn],
        "missing_turns": [
            {"case_id": case_id, "turn": turn_number}
            for case_id, turn_number in sorted(human.keys() - azure.keys())
        ],
        "disagreements": disagreements,
    }


def compare_judgments(inspect_log_path, human_review_path):
    log = read_eval_log(str(inspect_log_path))
    human = json.loads(human_review_path.read_text(encoding="utf-8"))
    baseline = json.loads((human_review_path.parent / human["source"]).read_text(encoding="utf-8"))
    if baseline["dataset"] != human["dataset"] or baseline["model_id"] != human["agent_model"]:
        raise ValueError("Human review and saved run have different provenance")
    saved_turns = {case["case_id"]: case["turns"] for case in baseline["cases"]}

    azure_turns = []
    for sample in log.samples or []:
        score = (sample.scores or {}).get("answer_quality")
        if score is None:
            continue
        if sample.store.get("recorded_turns") != saved_turns.get(sample.id):
            raise ValueError(f"Recorded replies differ for {sample.id}")
        azure_turns.extend(score.metadata["turns"])
    if not azure_turns:
        raise ValueError("The Inspect log contains no Azure judgment records")

    report = compare_turns(human["turns"], azure_turns)
    report["source"] = human["source"]
    report["inspect_log"] = str(inspect_log_path)
    report["human_review"] = str(human_review_path)
    report["judge_model"] = log.eval.task_args.get("judge_model")
    return report


def main():
    parser = argparse.ArgumentParser(description="Compare an Inspect judge run with human reviews.")
    parser.add_argument("inspect_log", type=Path)
    parser.add_argument("--human", type=Path, default=EVAL_DIR / "results" / "holdout_results_manual_judgments.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = compare_judgments(args.inspect_log, args.human)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    overall = report["overall"]
    print(f"Agreement: {overall['matches']}/{overall['pairs']} matched ({overall['possible_pairs']} possible)")
    for name, result in report["dimensions"].items():
        print(f"{name}: {result['matches']}/{result['pairs']} matched, "
              f"{result['pass']}/{result['applicable']} passed, kappa={result['kappa']}")


if __name__ == "__main__":
    main()
