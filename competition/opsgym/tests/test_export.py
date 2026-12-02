import json

from opsgym.export import export_prompts, export_reference
from opsgym.runner import TOOL_SCHEMAS


def _rows(p):
    return [json.loads(l) for l in open(p)]


def test_reference_export_shapes(tmp_path):
    out = export_reference(tmp_path, seeds=[0], templates=["clean_pycache", "count_5xx"])
    grpo, sft = _rows(out["offline_grpo"]), _rows(out["sft"])
    assert out["sft_rows"] == 2 and len(sft) == 2
    assert len(grpo) + out["tied_groups_skipped"] == 2 and grpo
    g = grpo[0]
    assert [m["role"] for m in g["prompt"]] == ["system", "user"]
    assert len(g["completions"]) == len(g["rewards"]) == 3 and len(set(g["rewards"])) > 1
    assert json.loads(g["tools"]) == TOOL_SCHEMAS
    for comp in g["completions"]:
        assert comp[0]["role"] == "assistant" and comp[-1]["role"] == "assistant"
    s = sft[0]["prompt"]
    assert [m["role"] for m in s[:3]] == ["system", "user", "assistant"]
    ids = set()
    for m in s:
        for tc in m.get("tool_calls", []):
            assert isinstance(tc["function"]["arguments"], str)
            json.loads(tc["function"]["arguments"])
            ids.add(tc["id"])
        if m["role"] == "tool":
            assert m["tool_call_id"] in ids and m["name"]
    assert s[-1]["tool_calls"][0]["function"]["name"] == "finish"


def test_prompt_export(tmp_path):
    out = export_prompts(tmp_path, seeds=[0, 1], templates=["clean_pycache"])
    rows = _rows(out["prompts"])
    assert len(rows) == 2 and rows[0]["opsgym_template"] == "clean_pycache" and rows[1]["opsgym_seed"] == 1
    assert rows[0]["prompt"] != rows[1]["prompt"] or rows[0]["opsgym_seed"] != rows[1]["opsgym_seed"]
