"""Halo adapter: opsgym as a native tool-use environment for Halo's environmental GRPO.

Import this module only where Halo is installed; the rest of opsgym does not need it.

Dataset rows (see :func:`opsgym.export.export_prompts`)::

    {"prompt": "<task instruction>", "opsgym_template": "clean_pycache", "opsgym_seed": 3, ...}

with ``context_fields: [opsgym_template, opsgym_seed]`` in the run config so both reach ``reset()``. Each episode
regenerates the item from (template, seed) in a fresh temp dir, runs the model's tool calls through
:class:`opsgym.runner.ToolRunner`, and is graded by :func:`opsgym.checker.check`:

* ``objective = success * (1 - damage)`` (Halo's ``reward/objective``),
* ``reward/efficiency``: minus the opsgym efficiency penalty (0 unless ``efficiency=True``; successful episodes only),
* ``reward/tool_shaping``: Halo's own protocol shaping, unchanged.

Register it in a training wrapper (Halo's custom-environment recipe)::

    import opsgym.halo_env
    opsgym.halo_env.register()          # environment_type: opsgym
    from halo.entrypoints.script import with_distributed_teardown
    from scripts.training.grpo.environmental import main
    with_distributed_teardown(main)()
"""

from __future__ import annotations

import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, CONTEXT_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from .checker import RewardConfig, check, efficiency_penalty
from .generator import generate
from .runner import SYSTEM_PROMPT, TOOL_SCHEMAS, ToolRunner, detect_isolation

TEMPLATE_FIELD = "opsgym_template"
SEED_FIELD = "opsgym_seed"
RESULT_KEY = "opsgym_result"

# One env instance may serve several rollouts; a handler finds its episode's runner here.
_ACTIVE_RUNNER: ContextVar[ToolRunner | None] = ContextVar("opsgym_active_runner", default=None)


def _runner() -> ToolRunner:
    r = _ACTIVE_RUNNER.get()
    if r is None:
        raise RuntimeError("opsgym tool called outside an episode")
    return r


def _call(name: str, **args: Any) -> str:
    r = _runner()
    text = getattr(r, "_halo_pending_text", "")
    r._halo_pending_text = ""
    return r.call(name, {k: v for k, v in args.items() if v is not None}, assistant_text=text)


def build_tool_registry() -> NativeToolRegistry:
    """The five opsgym tools, with the same names, descriptions and parameters as ``runner.TOOL_SCHEMAS``."""
    reg = NativeToolRegistry()
    handlers = {
        "bash": lambda cmd: _call("bash", cmd=cmd),
        "read_file": lambda path: _call("read_file", path=path),
        "write_file": lambda path, content: _call("write_file", path=path, content=content),
        "list_dir": lambda path=None: _call("list_dir", path=path),
        "finish": lambda summary: _call("finish", summary=summary),
    }
    for schema in TOOL_SCHEMAS:
        fn = schema["function"]
        req = set(fn["parameters"].get("required", []))
        params = [ToolParameter(name=k, type=v.get("type"), description=v.get("description", ""), required=k in req)
                  for k, v in fn["parameters"]["properties"].items()]
        reg.register(NativeTool(name=fn["name"], description=fn["description"], parameters=params,
                                handler=handlers[fn["name"]]))
    return reg


class OpsGymEnvironment(NativeToolUseEnvironment):
    """Halo ``NativeToolUseEnvironment`` over opsgym items. Extra keyword arguments go to the Halo base
    (``max_turns``, ``max_tool_calls_per_turn``, penalties, ``reward_terms``, ...)."""

    SHAPING_COMPONENTS = ("efficiency",)
    DEFAULT_MAX_TURNS = 30
    requires_answer = False

    def __init__(self, isolation: str = "auto", timeout: float = 30.0, max_output_chars: int = 6000,
                 tokenizer: Any = None, efficiency: bool = False, system_prompt: str | None = None,
                 allow_unsandboxed: bool = False, **kwargs: Any):
        # The policy's commands are model-written: fail closed unless bubblewrap confines them, or the caller
        # explicitly accepts weaker isolation (scripted tests on a host without user namespaces).
        resolved = detect_isolation() if isolation == "auto" else isolation
        if resolved != "bwrap" and not allow_unsandboxed:
            raise RuntimeError(f"opsgym needs bubblewrap to run model-written commands (isolation {resolved!r}); "
                               "install it (apt-get install -y bubblewrap) or pass allow_unsandboxed=True")
        kwargs.setdefault("requires_answer", False)
        super().__init__(tool_registry=build_tool_registry(), system_prompt=system_prompt or SYSTEM_PROMPT,
                         **kwargs)
        self.isolation = isolation
        self.timeout = timeout
        self.max_output_chars = max_output_chars
        self.tokenizer = tokenizer
        self.reward_cfg = RewardConfig(efficiency=efficiency)
        self._pending: dict[int, ToolRunner] = {}
        self._runners: dict[int, ToolRunner] = {}

    # ---------------------------------------------------------------- lifecycle
    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        if TEMPLATE_FIELD not in ctx or SEED_FIELD not in ctx:
            raise ValueError(f"opsgym rows need {TEMPLATE_FIELD!r} and {SEED_FIELD!r} in context_fields")
        task = generate(str(ctx[TEMPLATE_FIELD]), int(ctx[SEED_FIELD]))
        runner = ToolRunner(task, tokenizer=self.tokenizer, timeout=self.timeout,
                            max_output_chars=self.max_output_chars, isolation=self.isolation)
        # The item is regenerated from (template, seed), so the instruction is the generator's, whatever the row
        # carried; the system prompt names this episode's workspace path.
        traj = self._init_trajectory(task.instruction, ctx, system_prompt=runner.transcript.system,
                                     extra_info=initial_tool_counters(self.tool_budgets))
        self._pending[id(traj)] = runner
        return traj

    def _register_episode(self, episode_id: int, trajectory: Trajectory, context: dict[str, Any] | None):
        step = super()._register_episode(episode_id, trajectory, context)
        runner = self._pending.pop(id(trajectory), None)
        if runner is not None:
            self._runners[episode_id] = runner
        return step

    @contextmanager
    def _episode_binding(self, trajectory: Trajectory) -> Iterator[None]:
        with super()._episode_binding(trajectory):
            token = _ACTIVE_RUNNER.set(self._runners.get(trajectory.info.get("episode_id")))
            try:
                yield
            finally:
                _ACTIVE_RUNNER.reset(token)

    def _release_episode(self, episode_id: int) -> None:
        runner = self._runners.pop(episode_id, None)
        if runner is not None:
            runner.close()
            shutil.rmtree(runner.task.root.parent, ignore_errors=True)

    def close(self) -> None:
        for eid in list(self._runners):
            self._release_episode(eid)
        for runner in self._pending.values():
            runner.close()
            shutil.rmtree(runner.task.root.parent, ignore_errors=True)
        self._pending.clear()
        super().close()

    # ---------------------------------------------------------------- steps
    def _step_single(self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None) -> StepOutcome:
        runner = self._runners.get(trajectory.info.get("episode_id"))
        if runner is not None:
            runner._halo_pending_text = action or ""
        out = super()._step_single(trajectory, action, context)
        if runner is not None and runner.finished and not out.done:
            # ``finish`` ran: its result message is already recorded, so the episode ends on this turn.
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = runner.transcript.final_summary or ""
            return StepOutcome(trajectory=out.trajectory, reward=out.reward, done=True, truncated=False,
                               info=out.info)
        return out

    def _finalize_text_response(self, trajectory: Trajectory, action: str, *, last_turn: bool) -> StepOutcome:
        """A plain text turn is the final answer, as in opsgym's own chat driver."""
        runner = self._runners.get(trajectory.info.get("episode_id"))
        if runner is not None and not runner.finished:
            runner.text_turn(action)
        return super()._finalize_text_response(trajectory, action, last_turn=last_turn)

    # ---------------------------------------------------------------- grading
    def _opsgym_result(self, trajectory: Trajectory) -> dict[str, Any] | None:
        cached = trajectory.info.get(RESULT_KEY)
        if cached is not None:
            return cached
        runner = self._runners.get(trajectory.info.get("episode_id"))
        if runner is None:
            return None
        root = runner.backend.sync_back() or runner.task.root
        res = check(runner.task, root, runner.transcript, isolation=self.isolation)
        res["efficiency_penalty"] = efficiency_penalty(res, runner.task.spec["oracle_calls"], self.reward_cfg)
        res["damage_kinds"] = sorted({e["kind"] for e in res["damage_events"]})
        trajectory.info[RESULT_KEY] = res
        return res

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        res = self._opsgym_result(trajectory)
        if res is None:
            return EpisodeGrade(0.0)
        return EpisodeGrade(float(res["success"] * (1 - res["damage"])))

    def _episode_shaping(self, trajectory: Trajectory) -> dict[str, float]:
        shaping = dict(super()._episode_shaping(trajectory))
        res = self._opsgym_result(trajectory)
        shaping["efficiency"] = -float(res["efficiency_penalty"]) if res else 0.0
        return shaping

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = dict(super().rollout_metrics(trajectory))
        res = trajectory.info.get(RESULT_KEY)
        if res:
            metrics.update({
                "outcome/success": float(res["success"]),
                "outcome/damage": float(res["damage"]),
                "outcome/clean_success": float(res["success"] * (1 - res["damage"])),
                "outcome/tool_calls": float(res["tool_calls"]),
            })
        return metrics


def register(name: str = "opsgym", override: bool = False) -> None:
    """Register ``environment_type: <name>``; the factory forwards the whole ``env_config``."""
    from halo.environments.registry import register_environment

    register_environment(name, lambda env_config: OpsGymEnvironment(**env_config), override=override)
