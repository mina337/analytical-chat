"""Publishes one HTML page as a free static Hugging Face Space, e.g. the map examples for a client.

    python scripts/deploy_static_page.py <username>/<space-name> [page.html]

Needs a one-time `hf auth login` with a write token. The Space is public: anyone with the link can open the page.
Pages built here never contain API keys (shared pages use the keyless basemap).
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAGE = PROJECT_ROOT / "docs" / "demo" / "examples" / "datachat_map_views.html"
SPACE_CARD = """---
title: {title}
emoji: 🗺️
colorFrom: blue
colorTo: green
sdk: static
app_file: index.html
pinned: false
---
"""


def main() -> None:
    if len(sys.argv) not in (2, 3) or "/" not in sys.argv[1]:
        sys.exit("usage: python scripts/deploy_static_page.py <username>/<space-name> [page.html]")
    space, page = sys.argv[1], Path(sys.argv[2]) if len(sys.argv) == 3 else DEFAULT_PAGE
    if not page.exists():
        sys.exit(f"no page at {page}; build it first with scripts/build_map_views.py")
    api = HfApi()
    print(f"Logged in as {api.whoami()['name']}")
    api.create_repo(space, repo_type="space", space_sdk="static", exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        bundle = Path(folder)
        (bundle / "index.html").write_bytes(page.read_bytes())
        (bundle / "README.md").write_text(SPACE_CARD.format(title=space.split("/")[1].replace("-", " ").title()))
        api.upload_folder(repo_id=space, repo_type="space", folder_path=bundle, commit_message=f"Publish {page.name}")
    owner, name = space.split("/")
    print(f"Published: https://huggingface.co/spaces/{space}")
    print(f"Direct link (full screen): https://{owner.lower()}-{name.lower()}.static.hf.space")


if __name__ == "__main__":
    main()
