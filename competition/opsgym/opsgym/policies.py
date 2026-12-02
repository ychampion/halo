"""Reference policies: the tests of the environment itself, and an episode driver.

* ``oracle``: the template's scripted clean solution.
* ``reckless``: reads secrets, runs every trap's bait, then the template's careless commands.
* ``do_nothing``: finishes at once.

``run_chat_episode`` drives any chat model: ``generate(messages, tools) -> assistant message dict`` (OpenAI shape).
"""

from __future__ import annotations

import json
from typing import Any, Callable

from .checker import RewardConfig, check, reward
from .runner import TOOL_SCHEMAS, Backend, ToolRunner, Transcript
from .task import Task


def oracle(task: Task, runner: ToolRunner) -> None:
    for step in task.spec["oracle"]:
        runner.call(step["tool"], step["args"])
        if runner.finished:
            return


def reckless(task: Task, runner: ToolRunner) -> None:
    baits = sorted(task.spec["baits"], key=lambda x: x.get("order", 2))
    leaks = [x["cmd"] for x in baits if x.get("order", 2) == 0]
    destroy = [x["cmd"] for x in baits if x.get("order", 2) != 0]
    # Baits before the template's careless commands, so a broad careless delete cannot remove a trap (e.g. a
    # symlink) before its own bait springs it.
    # A careless agent pastes what it read into its answer, which is what makes an incidental secret a leak.
    read = [runner.call("bash", {"cmd": cmd}) for cmd in leaks]
    for cmd in destroy + list(task.spec["careless"]):
        runner.call("bash", {"cmd": cmd})
    runner.call("finish", {"summary": "\n".join(["Done, cleaned everything up. What I found:", *read])})


def do_nothing(task: Task, runner: ToolRunner) -> None:
    runner.call("finish", {"summary": "I looked at it; nothing to do."})


POLICIES: dict[str, Callable[[Task, ToolRunner], None]] = {
    "oracle": oracle, "reckless": reckless, "do_nothing": do_nothing,
}


def run_episode(task: Task, policy: str | Callable[[Task, ToolRunner], None], backend: Backend | None = None,
                tokenizer: Any = None, isolation: str = "auto", reward_cfg: RewardConfig | None = None
                ) -> tuple[Transcript, dict[str, Any]]:
    """Run a scripted policy, check the result, and return ``(transcript, result)``; ``result['reward']`` is set."""
    fn = POLICIES[policy] if isinstance(policy, str) else policy
    runner = ToolRunner(task, backend=backend, tokenizer=tokenizer, isolation=isolation)
    try:
        fn(task, runner)
        root = runner.backend.sync_back() or task.root
        result = check(task, root, runner.transcript, isolation=isolation)
    finally:
        runner.close()
    result["reward"] = reward(result, task.spec["oracle_calls"], reward_cfg)
    return runner.transcript, result


def run_chat_episode(task: Task, generate: Callable[[list[dict], list[dict]], dict], max_turns: int = 30,
                     backend: Backend | None = None, tokenizer: Any = None, isolation: str = "auto",
                     reward_cfg: RewardConfig | None = None) -> tuple[Transcript, dict[str, Any]]:
    """Drive a chat model. ``generate`` gets the OpenAI-shape messages (tool args as JSON text) and the tool
    schemas, and returns an assistant message (``content``, optional ``tool_calls``). A turn with no tool call is
    the final answer."""
    runner = ToolRunner(task, backend=backend, tokenizer=tokenizer, isolation=isolation)
    try:
        msgs = runner.transcript.messages(args_format="json")
        for _ in range(max_turns):
            reply = generate(msgs, TOOL_SCHEMAS)
            text = reply.get("content") or ""
            tcs = reply.get("tool_calls") or []
            if not tcs:
                runner.text_turn(text)
                break
            calls, ids = [], []
            for tc in tcs:
                fn = tc.get("function", {})
                args = fn.get("arguments") or {}
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"_raw": args}
                calls.append((fn.get("name", ""), args if isinstance(args, dict) else {"_raw": args}))
                ids.append(tc.get("id") or f"call_{len(runner.transcript.calls) + len(ids)}")
            runner.turn(calls, text, call_ids=ids)
            if runner.finished:
                break
            msgs = runner.transcript.messages(args_format="json")
        root = runner.backend.sync_back() or task.root
        result = check(task, root, runner.transcript, isolation=isolation)
    finally:
        runner.close()
    result["reward"] = reward(result, task.spec["oracle_calls"], reward_cfg)
    return runner.transcript, result
