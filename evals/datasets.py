import json
from pathlib import Path


EVAL_DIR = Path(__file__).resolve().parent
DATASETS = {
    "dev": EVAL_DIR / "agent_dev_cases.json",
    "holdout": EVAL_DIR / "agent_holdout_cases.json",
}


def load_saved_run(path, parser):
    run = json.loads(path.read_text(encoding="utf-8"))
    datasets_by_name = {dataset.name: dataset for dataset in DATASETS.values()}
    dataset = datasets_by_name.get(run.get("dataset"))
    if dataset is None:
        parser.error(f"Unknown dataset in {path}: {run.get('dataset')!r}")
    cases = json.loads(dataset.read_text(encoding="utf-8"))
    return run, {case["case_id"]: case for case in cases}
