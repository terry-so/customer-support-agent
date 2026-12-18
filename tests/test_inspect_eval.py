import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from inspect_ai.model import ModelName, ModelOutput
from inspect_ai.scorer import CORRECT, INCORRECT, SampleScore, Score
from inspect_ai.solver import TaskState

from evals import inspect_eval
from evals.compare_judgments import compare_turns


def test_azure_judge_requests_once_per_turn(monkeypatch):
    sample = next(s for s in inspect_eval.load_samples() if s.id == "dev-004")
    state = replay(sample, inspect_eval.replay_solver())
    model = "openrouter/openai/gpt-6-luna"
    checks = {name: {"verdict": "pass", "reason": "Stub verdict"}
              for name in inspect_eval.Judgment.model_fields}
    generate = AsyncMock(return_value=ModelOutput.from_content(model, json.dumps(checks)))

    def get_model(model_id, *, provider, config):
        assert model_id == model
        assert provider == {"only": ["azure"], "allow_fallbacks": False}
        return SimpleNamespace(generate=generate)

    monkeypatch.setattr(inspect_eval, "get_model", get_model)
    score = asyncio.run(inspect_eval.answer_quality(model)(state, state.target))
    assert generate.await_count == 2
    for turn, call in enumerate(generate.await_args_list, start=1):
        prompt = json.loads(call.args[0][1].content)
        assert len(prompt["conversation"]) == turn
        assert score.metadata["turns"][turn - 1]["checks"] == checks


def test_answer_pass_rates_count_applicable_turns():
    def sample(*verdicts):
        turns = []
        for verdict in verdicts:
            checks = {name: {"verdict": "pass"} for name in inspect_eval.Judgment.model_fields}
            checks["citations"]["verdict"] = verdict
            turns.append({"checks": checks})
        return SampleScore(score=Score(value=len(turns), metadata={"turns": turns}))

    calculate = inspect_eval.answer_pass_rates()
    rates = calculate([sample("pass", "pass"), sample("fail"), sample("not_applicable")])
    assert rates == {"disposition": 1, "correctness": 1, "grounding": 1, "citations": 2 / 3}
    assert "citations" not in calculate([sample("not_applicable")])


def test_comparison_reproduces_historical_agreement():
    results = inspect_eval.EVAL_DIR / "results"
    human = json.loads((results / "holdout_results_manual_judgments.json").read_text(encoding="utf-8"))
    gemini = json.loads((results / "holdout_results_judgments.json").read_text(encoding="utf-8"))
    result = compare_turns(human["turns"], gemini["turns"])
    assert result["overall"] == {"matches": 136, "pairs": 144, "possible_pairs": 144}
    assert len(result["disagreements"]) == 8
    assert result["dimensions"]["citations"]["not_applicable"] == 17


def replay(sample, solve):
    state = TaskState(
        model=ModelName("mockllm/model"), sample_id=sample.id, epoch=1,
        input=sample.input, messages=[], metadata=sample.metadata,
    )
    generate = AsyncMock()
    assert asyncio.run(solve(state, generate)) is state
    generate.assert_not_called()
    return state


@pytest.mark.parametrize("split, count", [("dev", 5), ("holdout", 30)])
def test_saved_replay(split, count):
    samples = inspect_eval.load_samples(split)
    assert len(samples) == count
    path = inspect_eval.EVAL_DIR / "results" / f"{split}_results.json"
    run = json.loads(path.read_text(encoding="utf-8"))
    solve = inspect_eval.replay_solver(split)
    grade = inspect_eval.tool_correctness()
    for sample in samples:
        state = replay(sample, solve)
        turns = next(c["turns"] for c in run["cases"] if c["case_id"] == sample.id)
        assert state.store.get("recorded_turns") == turns
        assert state.output.model == run["model_id"]
        assert state.output.completion == turns[-1]["answer"]

        score = asyncio.run(grade(state, state.target))
        if sample.id == "dev-004":
            assert score.value == INCORRECT
            assert score.explanation == "Turn 1: Unexpected tool search_policies"
        else:
            assert score.value == CORRECT


@pytest.mark.parametrize("problem, reason", [
    ("wrong_id", "Turn 1: lookup_order expected order_id"),
    ("missing", "Turn 1: Missing turn"),
    ("extra", "Turn 2: Unexpected extra turn"),
    ("error", "Turn 1: Execution error"),
])
def test_tool_failures(problem, reason):
    sample = next(s for s in inspect_eval.load_samples() if s.id == "dev-002")
    state = replay(sample, inspect_eval.replay_solver())
    turns = state.store.get("recorded_turns")

    if problem == "wrong_id":
        call = next(event for event in turns[0]["tool_trace"] if event["event"] == "call")
        call["args"]["order_id"] = "ABC-9999"
    elif problem == "missing":
        turns.clear()
    elif problem == "extra":
        turns.append(turns[0])
    elif problem == "error":
        turns[0]["error"] = {"type": "TimeoutError", "message": "Request timed out"}

    grade = inspect_eval.tool_correctness()
    score = asyncio.run(grade(state, state.target))
    assert score.value == INCORRECT
    assert reason in score.explanation
