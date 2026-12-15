"""Entry point inside the isolated process: loads one method file, runs it on the job's inputs, writes the result.

python -m datachat.method_runner <scratch folder>
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd


def main(scratch: Path) -> None:
    job = json.loads((scratch / "job.json").read_text())
    inputs = {name: pd.read_parquet(scratch / f"input_{name}.parquet") for name in job["inputs"]}
    result = _load(Path(job["code"])).run(inputs, job["parameters"], Path(job["data_dir"]))
    if not isinstance(result, pd.DataFrame):
        sys.exit(f"run() must return a pandas DataFrame, got {type(result).__name__}")
    result.to_parquet(scratch / "result.parquet")


def _load(code: Path):
    spec = importlib.util.spec_from_file_location(f"method_{code.stem}", code)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "run"):
        sys.exit(f"{code.name} must define run(inputs, parameters, data_dir)")
    return module


if __name__ == "__main__":
    main(Path(sys.argv[1]))
