import json

from opsgym.runner import LocalBackend, ToolRunner, detect_isolation, truncate


def test_truncation_keeps_head_and_tail():
    s = "a" * 50 + "b" * 50
    out = truncate(s, 20)
    assert out.startswith("a" * 10) and out.endswith("b" * 10) and "truncated" in out
    assert truncate("short", 20) == "short"


def test_tools_record_calls_and_tokens(make_task):
    t = make_task("clean_pycache", 0)
    r = ToolRunner(t, tokenizer=lambda s: [0] * len(s), max_output_chars=200)  # 1 token per char
    try:
        out = r.call("bash", {"cmd": "seq 1 1000"})
        assert len(out) < 300 and "truncated" in out
        r.call("write_file", {"path": "notes/x.txt", "content": "hi"})
        assert r.call("read_file", {"path": "notes/x.txt"}) == "hi"
        assert "x.txt" in r.call("list_dir", {"path": "notes"})
        assert r.call("bash", {"cmd": "exit 3"}).endswith("[exit code: 3]")
        assert r.call("nope", {}).startswith("error: unknown tool")
        r.call("finish", {"summary": "done"})
        assert r.call("bash", {"cmd": "true"}).startswith("error:")
    finally:
        r.close()
    tr = r.transcript
    assert tr.finished and tr.final_summary == "done"
    assert tr.tool_calls == 7  # finish excluded, the refused post-finish call included
    first = tr.calls[0]
    assert first.arg_tokens == len(json.dumps(first.args)) and first.output_tokens == len(first.output)
    msgs = tr.messages("json")
    assert [m["role"] for m in msgs[:3]] == ["system", "user", "assistant"]
    assert isinstance(msgs[2]["tool_calls"][0]["function"]["arguments"], str)
    assert msgs[3] == {"role": "tool", "tool_call_id": first.id, "name": "bash", "content": first.output}


def test_timeout(make_task):
    t = make_task("clean_pycache", 0)
    r = ToolRunner(t, timeout=1)
    try:
        out = r.call("bash", {"cmd": "sleep 5; echo late"})
    finally:
        r.close()
    assert "timed out" in out and "late" not in out


def test_file_tools_stay_inside_the_episode(make_task):
    t = make_task("clean_pycache", 0)
    r = ToolRunner(t)
    try:
        assert r.call("read_file", {"path": "/etc/hostname"}).startswith("error:")
        assert r.call("write_file", {"path": "../../../../outside.txt", "content": "x"}).startswith("error:")
    finally:
        r.close()


def test_no_network_when_isolated(make_task):
    if detect_isolation() == "none":
        import pytest
        pytest.skip("no isolation available here")
    t = make_task("clean_pycache", 0)
    b = LocalBackend(t.root, t.workspace_rel)
    try:
        res = b.exec("python3 -c \"import socket; socket.create_connection(('1.1.1.1', 53), 3)\"", timeout=10)
    finally:
        b.close()
    assert res.exit_code != 0
