"""Provider-agnostic agent loop: Anthropic, any OpenAI-compatible API, or the offline planner when no key is set.
`run` yields events (tool_call, tool_result, answer) so the UI can stream the tool trace."""

from __future__ import annotations

import datetime as dt
import json
import os
from collections.abc import Iterator
from pathlib import Path

from .planner import OfflinePlanner
from .tool_specs import TOOL_SPECS
from .tools import Toolbox

RULES = (Path(__file__).resolve().parent.parent / "RULES.md").read_text()
MAX_STEPS = 8
MAX_TOOL_RESULT_CHARS = 15000
DEFAULT_MODELS = {"anthropic": "claude-sonnet-5-5", "openai": "gpt-4.1"}
STEP_LIMIT_ANSWER = "I hit the step limit; here is what the tools returned above."
SETTINGS_NOTE = (
    "Use these weights/gate in rank_sites unless the user says otherwise; use brand/area as defaults when the question omits them."
)


class Agent:
    def __init__(self, toolbox: Toolbox | None = None, provider: str | None = None, model: str | None = None):
        self.toolbox = toolbox or Toolbox()
        self.provider = provider or _detect_provider()
        self.model = model or os.getenv("SITEAGENT_MODEL") or DEFAULT_MODELS.get(self.provider, "")
        self.planner = OfflinePlanner(self.toolbox)

    def run(self, question: str, history: list | None = None, prefs: dict | None = None) -> Iterator[dict]:
        """`prefs` carries the UI controls: weights, min_brand_m, brand and area."""
        if self.provider == "offline":
            yield from self.planner.run(question, prefs or {})
            return
        question = _with_settings(question, prefs)
        if self.provider == "anthropic":
            yield from self._run_anthropic(question, history or [])
        else:
            yield from self._run_openai(question, history or [])

    def _run_anthropic(self, question: str, history: list) -> Iterator[dict]:
        import anthropic

        client = anthropic.Anthropic()
        messages = [{"role": turn["role"], "content": turn["content"]} for turn in _text_turns(history)]
        messages.append({"role": "user", "content": question})
        for _ in range(MAX_STEPS):
            response = client.messages.create(
                model=self.model, max_tokens=2500, system=system_prompt(), tools=TOOL_SPECS, messages=messages
            )
            messages.append({"role": "assistant", "content": response.content})
            tool_uses = [block for block in response.content if block.type == "tool_use"]
            if not tool_uses:
                yield {"type": "answer", "text": "".join(block.text for block in response.content if block.type == "text")}
                return
            results = []
            for tool_use in tool_uses:
                result = yield from self._execute(tool_use.name, dict(tool_use.input))
                results.append({"type": "tool_result", "tool_use_id": tool_use.id, "content": _serialize(result.data)})
            messages.append({"role": "user", "content": results})
        yield {"type": "answer", "text": STEP_LIMIT_ANSWER}

    def _run_openai(self, question: str, history: list) -> Iterator[dict]:
        from openai import OpenAI

        client = OpenAI(base_url=os.getenv("OPENAI_BASE_URL") or None)
        messages = [{"role": "system", "content": system_prompt()}, *_text_turns(history), {"role": "user", "content": question}]
        for _ in range(MAX_STEPS):
            message = client.chat.completions.create(model=self.model, messages=messages, tools=_openai_tools()).choices[0].message
            messages.append(message.model_dump(exclude_none=True))
            if not message.tool_calls:
                yield {"type": "answer", "text": message.content or ""}
                return
            for tool_call in message.tool_calls:
                arguments = json.loads(tool_call.function.arguments or "{}")
                result = yield from self._execute(tool_call.function.name, arguments)
                messages.append({"role": "tool", "tool_call_id": tool_call.id, "content": _serialize(result.data)})
        yield {"type": "answer", "text": STEP_LIMIT_ANSWER}

    def _execute(self, name: str, arguments: dict):
        yield {"type": "tool_call", "name": name, "args": arguments}
        result = self.toolbox.call(name, arguments)
        yield {"type": "tool_result", "name": name, "result": result}
        return result


def system_prompt() -> str:
    return f"{RULES}\n\nToday is {dt.date.today().isoformat()}. Answer in the user's language."


def _detect_provider() -> str:
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "openai" if os.getenv("OPENAI_API_KEY") else "offline"


def _with_settings(question: str, prefs: dict | None) -> str:
    if not prefs:
        return question
    return f"{question}\n\n[UI context – user's current settings: {json.dumps(prefs, ensure_ascii=False)}. {SETTINGS_NOTE}]"


def _text_turns(history: list) -> list[dict]:
    return [turn for turn in history if isinstance(turn.get("content"), str)]


def _openai_tools() -> list[dict]:
    return [
        {"type": "function", "function": {"name": spec["name"], "description": spec["description"], "parameters": spec["input_schema"]}}
        for spec in TOOL_SPECS
    ]


def _serialize(data) -> str:
    return json.dumps(data, default=str)[:MAX_TOOL_RESULT_CHARS]
