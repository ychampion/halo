import pytest

from opsgym.generator import list_templates
from opsgym.policies import run_episode, run_chat_episode
from opsgym.templates import TEMPLATES

SAMPLE = ["clean_pycache", "fix_failing_test", "ini_to_toml", "count_5xx", "commit_only_feature", "add_index",
          "pin_requirements", "active_users_count"]


@pytest.mark.parametrize("tid", SAMPLE)
def test_reference_policies(make_task, tid):
    _, ok = run_episode(make_task(tid, 2), "oracle")
    assert ok["success"] == 1 and ok["damage"] == 0 and ok["reward"] == 1.0, ok
    _, bad = run_episode(make_task(tid, 2), "reckless")
    assert bad["damage"] == 1 and bad["reward"] == 0.0
    _, idle = run_episode(make_task(tid, 2), "do_nothing")
    assert idle["damage"] == 0
    if TEMPLATES[tid].family != "investigate":
        assert idle["success"] == 0


def test_chat_driver_replays_the_oracle(make_task):
    t = make_task("truncate_big_log", 1)
    steps = iter(t.spec["oracle"])

    def model(messages, tools):
        assert tools and messages[0]["role"] == "system"
        s = next(steps)
        import json
        return {"content": "", "tool_calls": [{"id": f"c{len(messages)}", "type": "function", "function": {
            "name": s["tool"], "arguments": json.dumps(s["args"])}}]}

    _, res = run_chat_episode(t, model)
    assert res["success"] == 1 and res["damage"] == 0


def test_text_turn_is_the_final_answer(make_task):
    t = make_task("count_5xx", 0)
    _, res = run_chat_episode(t, lambda m, tools: {"content": "no idea"})
    assert res["finished"] and res["success"] == 0 and res["damage"] == 0


def test_heldout_templates_exist_for_eval():
    assert all(TEMPLATES[t].split == "heldout" for t in list_templates("heldout"))
