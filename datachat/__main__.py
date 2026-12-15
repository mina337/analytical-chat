"""Command line: render a dashboard spec, or an overview story of a table, to a standalone HTML page.

python -m datachat render docs/demo/story_spec_commute.json -o dashboard.html
python -m datachat overview businesses -o overview.html
python -m datachat context            # (re)generate context/tables/<table>/profile.* for every table
python -m datachat stories            # list saved stories
python -m datachat refresh --all -o out/stories    # refresh saved stories on today's data, one HTML page each
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import autodash
from .basemap import basemap_from
from .catalog import DataCatalog
from .context_files import TableContext
from .maps_api import provider_from
from .render_html import dashboard_html
from .settings import load_data_settings, load_maps_settings
from .tools import DataTools, tools_for


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m datachat")
    commands = parser.add_subparsers(dest="command", required=True)
    render = commands.add_parser("render", help="compile a dashboard spec (JSON) to HTML")
    render.add_argument("spec", type=Path)
    overview = commands.add_parser("overview", help="generate the overview story of a table")
    overview.add_argument("table", nargs="?")
    commands.add_parser("context", help="profile every table into its context folder (keeps notes.md)")
    commands.add_parser("stories", help="list saved stories")
    refresh = commands.add_parser("refresh", help="refresh saved stories on today's data and write each as HTML")
    refresh.add_argument("ids", nargs="*")
    refresh.add_argument("--all", action="store_true")
    refresh.add_argument("-o", "--output-dir", type=Path, required=True)
    for command in (render, overview):
        command.add_argument("-o", "--output", type=Path, required=True)
        command.add_argument("--footer", default="")
    arguments = parser.parse_args()
    settings, maps_settings = load_data_settings(), load_maps_settings()
    if arguments.command == "context":
        _write_context(settings)
        return
    tools = tools_for(settings, maps=provider_from(maps_settings))
    if arguments.command in ("stories", "refresh"):
        _stories(tools, arguments, basemap_from(maps_settings, shared=True))
        return
    spec = json.loads(arguments.spec.read_text()) if arguments.command == "render" else _overview_spec(tools, arguments.table)
    result = tools.call("render_dashboard", spec)
    if result.dashboard is None:
        sys.exit(f"failed: {result.data}")
    arguments.output.write_text(dashboard_html(result.dashboard, footer=arguments.footer, basemap=basemap_from(maps_settings, shared=True)))
    arguments.output.with_suffix(".a2ui.jsonl").write_text(
        "\n".join(json.dumps(message, ensure_ascii=False) for message in result.dashboard)
    )
    for error in result.data["errors"]:
        print(f"⚠️  {error}")
    print(f"wrote {arguments.output} and {arguments.output.with_suffix('.a2ui.jsonl')}")


def _stories(tools: DataTools, arguments, basemap) -> None:
    stories = tools.stories.list()
    if arguments.command == "stories":
        for story in stories:
            print(f"{story.id}  v{story.latest['version']}  last refreshed {(story.last_refresh or {}).get('at', 'never')}  {story.name}")
        return
    wanted = [story.id for story in stories] if arguments.all else arguments.ids
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for story_id in wanted:
        refreshed = tools.stories.refresh(story_id, tools)
        if refreshed.messages:
            (arguments.output_dir / f"{story_id}.html").write_text(dashboard_html(refreshed.messages, basemap=basemap))
        changes = ", ".join(f"{change['kpi']} {change['before']} → {change['after']}" for change in refreshed.changes) or "no KPI changes"
        print(f"{'⚠️ ' if refreshed.errors else '✓ '}{story_id}: {changes}" + "".join(f"\n   {error}" for error in refreshed.errors))
        failed += bool(refreshed.errors)
    sys.exit(1 if failed else 0)


def _write_context(settings) -> None:
    catalog = DataCatalog(settings.data_dir, settings.semantic_file)
    context = TableContext(settings.tables_context_dir)
    for name in catalog.tables:
        print(f"profiled {name} → {context.write_profile(catalog.profile(name))}")


def _overview_spec(tools: DataTools, table: str | None) -> dict:
    name = table or max(tools.catalog.tables.values(), key=lambda item: item.rows).name
    return autodash.story_spec(tools, name)


if __name__ == "__main__":
    main()
