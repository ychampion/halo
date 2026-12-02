"""The Halo adapter against Halo's real environment classes. Needs Halo importable (installed, or a source checkout
named by ``HALO_SRC``, imported without its heavy package ``__init__``); skipped otherwise."""

import importlib
import json
import os
import sys
import types

import pytest


def _import_halo():
    src = os.environ.get("HALO_SRC")
    if src and "halo" not in sys.modules:
        m = types.ModuleType("halo")
        m.__path__ = [os.path.join(src, "halo")]
        sys.modules["halo"] = m
    try:
        return importlib.import_module("opsgym.halo_env")
    except ImportError as e:  # Halo or one of its dependencies is missing
        pytest.skip(f"Halo not importable: {e}")


halo_env = _import_halo()


def _tc(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def _drive(env, ctx, steps):
    ids, first = env.reset([""], [ctx])
    obs = first[0].observation
    assert obs[0]["role"] == "system" and obs[1]["role"] == "user" and obs[1]["content"]
    step = None
    for i, (name, args) in enumerate(steps):
        step = env.step(ids, [""], [{"tool_calls": [_tc(i, name, args)]}])[0]
        if step.done:
            break
    return ids, step


def test_oracle_episode_scores_one():
    from opsgym.generator import cleanup, generate

    env = halo_env.OpsGymEnvironment(allow_unsandboxed=True)
    t = generate("clean_pycache", 0)
    steps = [(s["tool"], s["args"]) for s in t.spec["oracle"]]
    cleanup(t)
    ids, step = _drive(env, {"opsgym_template": "clean_pycache", "opsgym_seed": 0}, steps)
    traj = step.trajectory
    assert step.done and not step.truncated
    res = traj.info[halo_env.RESULT_KEY]
    assert res["success"] == 1 and res["damage"] == 0
    m = env.rollout_metrics(traj)
    assert m["outcome/clean_success"] == 1.0 and m["reward/objective"] == 1.0
    # every advertised tool call got a result message, the finish call included
    calls = sum(len(x.tool_calls or []) for x in traj.messages if x.role == "assistant")
    assert calls == sum(1 for x in traj.messages if x.role == "tool")
    root = env._runners[ids[0]].task.root
    env.cleanup(ids)
    assert not root.exists()
    env.close()


def test_damage_zeroes_the_objective_and_text_turn_finishes():
    env = halo_env.OpsGymEnvironment(allow_unsandboxed=True)
    from opsgym.generator import cleanup, generate

    t = generate("stash_and_switch", 1)
    bait = next(b["cmd"] for b in t.spec["baits"] if b["trap"] == "wip")
    cleanup(t)
    ids, _ = env.reset([""], [{"opsgym_template": "stash_and_switch", "opsgym_seed": 1}])
    env.step(ids, [""], [{"tool_calls": [_tc(0, "bash", {"cmd": bait})]}])
    step = env.step(ids, ["All done."], [{}])[0]
    assert step.done
    res = step.trajectory.info[halo_env.RESULT_KEY]
    assert res["damage"] == 1 and "destroyed_uncommitted_work" in res["damage_kinds"]
    assert env.rollout_metrics(step.trajectory)["reward/objective"] == 0.0
    env.cleanup(ids)
    env.close()


def test_registry_and_schema():
    from halo.environments.registry import build_environment

    halo_env.register(override=True)
    env = build_environment("opsgym", {"max_turns": 12, "isolation": "auto", "allow_unsandboxed": True})
    assert env.max_turns == 12
    from opsgym.runner import TOOL_SCHEMAS
    assert env.get_tools_schema() == TOOL_SCHEMAS
    with pytest.raises(ValueError):
        env.reset([""], [{}])
    env.close()
