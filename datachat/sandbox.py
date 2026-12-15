"""Runs a Python method in a separate process: inputs go in and the result comes out as Parquet files in a scratch
folder, with a time limit and a stripped environment. Where the operating system allows it, the process also gets
no network and may write only to its scratch folder (macOS sandbox-exec; Linux network namespace)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from functools import cache
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TIMEOUT_S = 180
ERROR_LINES = 6
THREADS = "2"
MACOS_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(allow file-write* (subpath "{scratch}") (literal "/dev/null") (literal "/dev/dtracehelper"))"""


class SandboxError(Exception):
    pass


def run_isolated(code: Path, inputs: dict[str, pd.DataFrame], parameters: dict, data_dir: Path) -> tuple[pd.DataFrame, str]:
    """The method's result table and a one-line description of how it was isolated."""
    with tempfile.TemporaryDirectory(prefix="method_") as folder:
        scratch = Path(os.path.realpath(folder))
        for name, frame in inputs.items():
            frame.to_parquet(scratch / f"input_{name}.parquet")
        job = dict(code=str(code), inputs=sorted(inputs), parameters=parameters, data_dir=str(Path(data_dir).resolve()))
        (scratch / "job.json").write_text(json.dumps(job, default=str))
        command, isolation = _isolated([sys.executable, "-m", "datachat.method_runner", str(scratch)], scratch)
        try:
            finished = subprocess.run(command, cwd=scratch, env=_environment(scratch), capture_output=True, text=True, timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            raise SandboxError(f"the method ran longer than {TIMEOUT_S} s and was stopped") from None
        if finished.returncode != 0:
            raise SandboxError(_last_lines(finished.stderr) or f"the method exited with code {finished.returncode}")
        return pd.read_parquet(scratch / "result.parquet"), isolation


def _isolated(command: list[str], scratch: Path) -> tuple[list[str], str]:
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return [
            "sandbox-exec",
            "-p",
            MACOS_PROFILE.format(scratch=scratch),
            *command,
        ], "separate process, no network, writes only to its scratch folder"
    if sys.platform.startswith("linux") and _network_namespaces_work():
        return ["unshare", "-rn", *command], "separate process, no network"
    return command, "separate process (this system offers no network isolation)"


@cache
def _network_namespaces_work() -> bool:
    if not shutil.which("unshare"):
        return False
    return subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode == 0


def _environment(scratch: Path) -> dict:
    """Only what Python needs: no API keys, proxies or user settings reach the method."""
    return dict(
        PATH=os.environ.get("PATH", "/usr/bin:/bin"), PYTHONPATH=str(PROJECT_ROOT), HOME=str(scratch), TMPDIR=str(scratch),
        PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=THREADS, OPENBLAS_NUM_THREADS=THREADS, MPLCONFIGDIR=str(scratch),
    )  # fmt: skip


def _last_lines(text: str) -> str:
    return "\n".join(line for line in text.strip().splitlines()[-ERROR_LINES:])
