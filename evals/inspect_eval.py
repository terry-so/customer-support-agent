from inspect_ai import Task, task
from inspect_ai.dataset import Sample, FieldSpec, json_dataset
from inspect_ai.solver import generate, Generate, Solver, solver, TaskState
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Scorer, Target, accuracy, scorer
from inspect_ai.scorer import Metric, SampleScore, metric
from inspect_ai.model import ChatMessageSystem, ChatMessageUser, GenerateConfig, ModelOutput, get_model
from pathlib import Path
import json

from evals.score import check_turn
from evals.judge import Judgment, RUBRIC

EVAL_DIR = Path(__file__).resolve().parent

def create_sample(case: dict) -> Sample:
    return Sample(
        id=case["case_id"],
        input=case["turns"][0]["user_message"],
        metadata=case
    )

def load_samples(split: str = "dev") -> list[Sample]:

    if split == 'dev':
        with open(str(EVAL_DIR / "agent_dev_cases.json"), "r", encoding="utf-8") as file:
            data = json.load(file)

    elif split == 'holdout':
        with open(str(EVAL_DIR / "agent_holdout_cases.json"), "r", encoding="utf-8") as file:
            data = json.load(file)

    else:
        raise Exception(f"{split} not found" )

    samples = []

    for case in data:
        samples.append(create_sample(case))

    return samples

def case_dict_maker(case_result_list: list):
    case_dict = {}
    for i in case_result_list:
        if i['case_id'] in case_dict:
            raise ValueError(f"Duplicate recorded case: {i['case_id']}")
        case_dict[i['case_id']] = i
    return case_dict

@solver
def replay_solver(split: str = "dev") -> Solver:

    if split == 'dev':
        with open(str(EVAL_DIR / "results" / "dev_results.json"), "r",
                   encoding="utf-8") as file:
            data = json.load(file)

    elif split == 'holdout':
        with open(str(EVAL_DIR / "results" / "holdout_results.json"), "r",
                   encoding="utf-8") as file:
            data = json.load(file)

    else:
        raise Exception(f"{split} not found" )

    if data["dataset"] != f"agent_{split}_cases.json":
        raise ValueError(f"Wrong dataset for {split}: {data['dataset']}")

    model_id = data["model_id"]
    case_result_list = data["cases"]
    case_lookup_dict = case_dict_maker(case_result_list)

    async def solve(state: TaskState, generate: Generate) -> TaskState:

        recorded = case_lookup_dict[state.sample_id]
        turns = recorded["turns"]

        state.store.set("recorded_turns", turns)

        if not turns or "error" in turns[-1]:
            return state

        final_answer = turns[-1]["answer"]

        state.output = ModelOutput.from_content(
            model=model_id,
            content=final_answer
        )

        return state

    return solve


@scorer(metrics=[accuracy()])
def tool_correctness() -> Scorer:

    async def grade(state: TaskState, target: Target) -> Score:
        expected_turns = state.metadata["turns"]
        recorded_turns = state.store.get("recorded_turns")
        failures = []

        for index, expected_turn in enumerate(expected_turns):
            recorded_turn = None
            if index < len(recorded_turns):
                recorded_turn = recorded_turns[index]

            for failure in check_turn(expected_turn, recorded_turn):
                failures.append(f"Turn {index + 1}: {failure}")

        for index in range(len(expected_turns), len(recorded_turns)):
            failures.append(f"Turn {index + 1}: Unexpected extra turn")

        if failures:
            return Score(value=INCORRECT, explanation="\n".join(failures))

        return Score(value=CORRECT, explanation="Tool checks passed")

    return grade


@metric
def answer_pass_rates() -> Metric:
    def calculate(samples: list[SampleScore]) -> dict[str, float]:
        # Count individual replies so every turn has the same weight.
        rates = {}
        for name in Judgment.model_fields:
            passed = 0
            applicable = 0
            for sample in samples:
                for turn in sample.score.metadata["turns"]:
                    if "checks" not in turn:
                        continue
                    verdict = turn["checks"][name]["verdict"]
                    if verdict in ("pass", "fail"):
                        applicable += 1
                    if verdict == "pass":
                        passed += 1

            if applicable:
                rates[name] = passed / applicable

        return rates

    return calculate


@scorer(metrics=[answer_pass_rates()])
def answer_quality(judge_model: str) -> Scorer:
    async def grade(state: TaskState, target: Target) -> Score:
        judge = get_model(
            judge_model,
            provider={"only": ["azure"], "allow_fallbacks": False},
            config=GenerateConfig(max_retries=0, max_tokens=2048),
        )
        recorded_turns = state.store.get("recorded_turns")
        conversation = []
        results = []
        for index, expected in enumerate(state.metadata["turns"]):
            result = {"case_id": state.sample_id, "turn": index + 1}
            results.append(result)
            if index >= len(recorded_turns):
                result["error"] = "Missing turn"
                continue
            turn = recorded_turns[index]
            if "error" in turn or not turn.get("answer"):
                result["error"] = turn.get("error", "Missing reply")
                continue

            conversation.append({
                "user": turn["user_message"],
                "evidence": [
                    {"tool": event["name"], "content": event["content"]}
                    for event in turn["tool_trace"]
                    if event["event"] == "result" and event["status"] == "success"
                ],
                "assistant": turn["answer"],
            })
            reference = {key: expected[key] for key in (
                "expected_disposition", "expected_facts", "prohibited_claims", "acceptable_sources"
            )}
            try:
                response = await judge.generate([
                    ChatMessageSystem(content=RUBRIC + "\nReturn only JSON matching this schema:\n"
                                      + json.dumps(Judgment.model_json_schema())),
                    ChatMessageUser(content=json.dumps({
                        "reference": reference, "conversation": conversation
                    }, ensure_ascii=False)),
                ])
                if response.usage:
                    result["usage"] = response.usage.model_dump(exclude_none=True)
                result["checks"] = Judgment.model_validate_json(response.completion).model_dump()
            except Exception as error:
                result["error"] = f"{type(error).__name__}: {error}"

        return Score(
            value=sum("checks" in result for result in results),
            metadata={"judge_model": judge_model, "provider": "azure", "rubric": RUBRIC, "turns": results},
        )

    return grade


@task
def customer_support(split: str = "dev", judge_model: str = "") -> Task:
    scorers = [tool_correctness()]
    if judge_model:
        if not judge_model.startswith("openrouter/"):
            raise ValueError("Use an openrouter/ model ID for Azure judging")
        scorers.append(answer_quality(judge_model))

    return Task(
        dataset=load_samples(split),
        solver=replay_solver(split),
        scorer=scorers
    )


if __name__ == "__main__":
    samples = load_samples()
    print((samples))
    # print(samples[3].input)
    # print(len(samples[3].metadata["turns"]))
