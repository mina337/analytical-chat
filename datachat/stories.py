"""Saved stories: a dashboard kept by id, as Nao keeps stories, so it can be reopened and refreshed on new data.

A story keeps the recipe, not the numbers: the dashboard spec (its named queries, components and bound text) plus the
setup steps it relied on (zones, routes, travel-time tables, method runs). Refreshing replays the setup and recompiles
the spec on today's data. Because every number in the text is bound to a query result, prose, KPIs and charts update
together, with no LLM rewrite. Each refresh records the KPI values, so the next one can say what changed.

One JSON file per story under context/stories/. Saving under an existing id adds a version; the latest one refreshes."""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .a2ui import BINDING, Surface

SETUP_TOOLS = ("radius_zone", "isochrone", "directions", "travel_times", "run_method")
SLUG = re.compile(r"[^a-z0-9]+")
MAX_ID_LENGTH = 48


@dataclass
class Story:
    id: str
    name: str
    question: str = ""
    versions: list[dict] = field(default_factory=list)
    last_refresh: dict | None = None

    @property
    def latest(self) -> dict:
        return self.versions[-1]


@dataclass
class Refresh:
    story: Story
    messages: list[dict] | None
    errors: list[str]
    changes: list[dict]


class StoryLibrary:
    def __init__(self, folder: Path | str | None):
        self.folder = Path(folder) if folder else None

    def list(self) -> list[Story]:
        if not self.folder or not self.folder.is_dir():
            return []
        return [self._read(path) for path in sorted(self.folder.glob("*.json"))]

    def get(self, story_id: str) -> Story:
        path = self._path(story_id)
        if not path.exists():
            raise KeyError(f"no story '{story_id}'; saved stories: {[story.id for story in self.list()]}")
        return self._read(path)

    def save(self, name: str, spec: dict, setup: list[dict], question: str = "", story_id: str = "") -> Story:
        """Saves a new story, or a new version of the story with this id."""
        story_id = story_id or slug(name)
        story = self.get(story_id) if self._path(story_id).exists() else Story(story_id, name, question)
        story.name, story.question = name, question or story.question
        story.versions.append(dict(version=len(story.versions) + 1, saved=_now(), spec=spec, setup=setup))
        self._write(story)
        return story

    def delete(self, story_id: str) -> bool:
        path = self._path(story_id)
        if path.exists():
            path.unlink()
            return True
        return False

    def refresh(self, story_id: str, tools) -> Refresh:
        """Replays the setup steps and recompiles the latest version on today's data; errors come back as data."""
        story = self.get(story_id)
        errors = []
        for step in story.latest["setup"]:
            result = tools.call(step["tool"], step["args"])
            if isinstance(result.data, dict) and "error" in result.data:
                errors.append(f"setup {step['tool']}: {result.data['error']}")
        rendered = tools.call("render_dashboard", story.latest["spec"])
        errors += rendered.data.get("errors", []) if isinstance(rendered.data, dict) else [str(rendered.data)]
        if "error" in rendered.data:
            errors.append(rendered.data["error"])
        kpis = Surface(rendered.dashboard).model.get("kpi", {}) if rendered.dashboard else {}
        changes = _changes((story.last_refresh or {}).get("kpis", {}), kpis)
        story.last_refresh = dict(at=_now(), version=story.latest["version"], kpis=kpis, errors=errors)
        self._write(story)
        return Refresh(story, rendered.dashboard, errors, changes)

    def _path(self, story_id: str) -> Path:
        if not self.folder:
            raise KeyError("no stories folder is configured")
        return self.folder / f"{slug(story_id)}.json"

    def _read(self, path: Path) -> Story:
        return Story(**json.loads(path.read_text()))

    def _write(self, story: Story) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        self._path(story.id).write_text(json.dumps(asdict(story), indent=1, ensure_ascii=False, default=str))


def recipe_from_trace(trace: list[dict]) -> tuple[dict, list[dict]] | None:
    """The last dashboard that rendered without errors in an answer, and the setup steps that succeeded before it."""
    for index in range(len(trace) - 1, -1, -1):
        step = trace[index]
        if (
            step.get("tool") == "render_dashboard"
            and not (step.get("result") or {}).get("errors")
            and "error" not in (step.get("result") or {})
        ):
            setup = [dict(tool=earlier["tool"], args=earlier["args"]) for earlier in trace[:index]
                     if earlier.get("tool") in SETUP_TOOLS and "error" not in (earlier.get("result") or {})]  # fmt: skip
            return step["args"], setup
    return None


def slug(text: str) -> str:
    plain = BINDING.sub("", text).lower()
    return SLUG.sub("_", plain).strip("_")[:MAX_ID_LENGTH].strip("_") or "story"


def _changes(before: dict, after: dict) -> list[dict]:
    return [dict(kpi=name, before=before[name], after=value) for name, value in after.items() if name in before and before[name] != value]


def _now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")
