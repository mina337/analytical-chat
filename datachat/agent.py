"""The data chat agent: an LLM tool loop (Anthropic or any OpenAI-compatible API) over DataTools, or the offline
story builder when no key is configured. `run` yields tool_call, tool_result and answer events for the UI."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator

from siteagent.config import DEFAULT_MODELS, LLMConfig, load_llm_config

from . import autodash
from .query_memory import QueryMemory
from .settings import DataSettings
from .tools import DataTools

MAX_STEPS = 16
MAX_TOKENS = 4000
MAX_TOOL_RESULT_CHARS = 15000
STEP_LIMIT_ANSWER = "I hit the step limit; the tool results above show how far I got."


class DataAgent:
    def __init__(
        self, tools: DataTools, settings: DataSettings, provider: str | None = None, config: LLMConfig | None = None,
        memory: QueryMemory | None = None,
    ):  # fmt: skip
        self.tools = tools
        self.memory = memory or QueryMemory(None)
        self.config = config or load_llm_config()
        self.provider = provider or self.config.provider
        self.model = self.config.model or DEFAULT_MODELS.get(self.provider, "")
        self.system = _system_prompt(settings, tools)

    def run(self, question: str, history: list | None = None) -> Iterator[dict]:
        self.tools.current_question = question
        if self.provider == "offline":
            yield from autodash.answer_offline(self.tools, question)
            return
        examples = self.memory.similar(question)
        if examples:
            yield {
                "type": "memory",
                "examples": [dict(id=entry.id, question=entry.question, similarity=score) for score, entry in examples],
            }
        prompt = with_examples(question, self.memory.prompt_block(question))
        if self.provider == "anthropic":
            yield from self._run_anthropic(prompt, history or [])
        else:
            yield from self._run_openai(prompt, history or [])

    def _run_anthropic(self, question: str, history: list) -> Iterator[dict]:
        import anthropic

        client = anthropic.Anthropic(api_key=self.config.api_key)
        messages = [*_text_turns(history), {"role": "user", "content": question}]
        for _ in range(MAX_STEPS):
            response = client.messages.create(
                model=self.model, max_tokens=MAX_TOKENS, system=self.system, tools=self.tools.specs(), messages=messages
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

        client = OpenAI(api_key=self.config.api_key, base_url=self.config.base_url)
        messages = [{"role": "system", "content": self.system}, *_text_turns(history), {"role": "user", "content": question}]
        for _ in range(MAX_STEPS):
            message = (
                client.chat.completions.create(model=self.model, messages=messages, tools=_openai_tools(self.tools), max_tokens=MAX_TOKENS)
                .choices[0]
                .message
            )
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
        result = self.tools.call(name, arguments)
        yield {"type": "tool_result", "name": name, "result": result}
        return result


def with_examples(question: str, examples: str) -> str:
    """The user's question, followed by confirmed worked examples when memory has similar ones."""
    return f"{question}\n\n<confirmed_examples>\n{examples}\n</confirmed_examples>" if examples else question


def _system_prompt(settings: DataSettings, tools: DataTools) -> str:
    rules = settings.rules_file.read_text() if settings.rules_file.exists() else ""
    schema = tools.catalog.prompt_context(settings.full_schema_up_to)
    return (
        f"{rules}\n\n## Data layer: {settings.name}\nDuckDB SQL dialect. Tables and columns:\n\n{schema}"
        f"\n\n{tools.geometry.prompt_context()}\n\n{tools.methods.prompt_context()}\n\n{_maps_context(tools)}"
        f"\n\nToday is {dt.date.today().isoformat()}. Answer in the user's language."
    )


def _maps_context(tools: DataTools) -> str:
    if tools.maps:
        return f"Live maps API: {tools.maps.name} (geocode, isochrone, directions and travel_times are available)."
    return "Live maps API: not configured. For travel-time questions, use radius_zone and say it is straight-line distance."


def _text_turns(history: list) -> list[dict]:
    return [
        {"role": turn["role"], "content": turn["content"]} for turn in history if isinstance(turn.get("content"), str) and turn["content"]
    ]


def _openai_tools(tools: DataTools) -> list[dict]:
    return [
        {"type": "function", "function": {"name": spec["name"], "description": spec["description"], "parameters": spec["input_schema"]}}
        for spec in tools.specs()
    ]


def _serialize(data) -> str:
    return json.dumps(data, default=str, ensure_ascii=False)[:MAX_TOOL_RESULT_CHARS]
