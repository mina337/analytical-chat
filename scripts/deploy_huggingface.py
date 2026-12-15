"""Deploys the app to a Hugging Face Space (Docker SDK, free CPU tier).

    python scripts/deploy_huggingface.py <username>/<space-name>

Needs a one-time `hf auth login` with a write token. Creates the Space if missing, stores config.toml as the
Space secret CONFIG_TOML (never uploaded as a file), and uploads code, every built region store
(data/store, data/store_dfw) and the deploy files.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.toml"
BUNDLE_ITEMS = [
    "app.py", "datachat_app.py", "RULES.md", "RULES_dfw.md", "pyproject.toml", "assets", "regions", "usecases",
    "siteagent", "datachat", "context", "data/store", "data/store_dfw", "deploy/start.sh",
]  # fmt: skip
IGNORED = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store")


def main() -> None:
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("usage: python scripts/deploy_huggingface.py <username>/<space-name>")
    space = sys.argv[1]
    api = HfApi()
    print(f"Logged in as {api.whoami()['name']}")
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    upload_config_secret(api, space)
    with tempfile.TemporaryDirectory() as folder:
        bundle = build_bundle(Path(folder))
        api.upload_folder(repo_id=space, repo_type="space", folder_path=bundle, commit_message="Deploy Atlas")
    print(f"Deployed. Build logs and app: https://huggingface.co/spaces/{space}")


def upload_config_secret(api: HfApi, space: str) -> None:
    if not CONFIG_FILE.exists():
        print("No config.toml: the Space will run the offline planner with no passcode.")
        return
    content = CONFIG_FILE.read_text()
    if "passcode" not in content or 'passcode = ""' in content:
        print("Warning: no passcode set in config.toml [app]; anyone with the link can use your LLM key.")
    api.add_space_secret(space, "CONFIG_TOML", content, description="Atlas config.toml (LLM key, passcode)")


def build_bundle(folder: Path) -> Path:
    for item in BUNDLE_ITEMS:
        source, target = PROJECT_ROOT / item, folder / item
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=IGNORED)
        else:
            shutil.copy2(source, target)
    shutil.copy2(PROJECT_ROOT / "deploy" / "Dockerfile", folder / "Dockerfile")
    shutil.copy2(PROJECT_ROOT / "deploy" / "huggingface" / "README.md", folder / "README.md")
    return folder


if __name__ == "__main__":
    main()
