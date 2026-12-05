"""Run opsgym episodes against a model served by a local vLLM, on one GPU node.

Shared by the one-command eval (``python -m opsgym.agent_eval``) and the Modal rollout jobs (``nemotron/rollout.py``),
so the numbers in both come from the same code. Every model-written command runs inside bubblewrap; the eval refuses
to start without it.

    python -m opsgym.agent_eval --model nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --seed 0 --out results/base-s0

Eval items: the held-out templates (task families no training row comes from) at ``--seeds`` task seeds each, ``--n``
samples per task. Eval seed ``k`` uses task seeds ``100000 + 1000 * k`` onwards, so each eval seed draws fresh tasks.
``--include-train`` adds the training templates at fresh seeds (half as many), an in-distribution check only: their
instructions come from the same small name pools as the training prompts and often repeat one word for word.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

EVAL_SEED_START = 100_000  # training samples use task seeds below this, evals at or above
EVAL_SEED_STRIDE = 1_000
URL = "http://127.0.0.1:8000"


def start_vllm(model: str, max_len: int, log_path: str = "/tmp/vllm.log", timeout: int = 3600,
               max_num_seqs: int = 128) -> subprocess.Popen:
    """Serve ``model`` as ``policy`` on port 8000 with Nemotron 3.5's tool and reasoning parsers; wait until healthy."""
    cmd = ["vllm", "serve", model, "--served-model-name", "policy", "--port", "8000",
           "--mamba-ssm-cache-dtype", "float32", "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
           "--reasoning-parser", "nemotron_v3", "--max-model-len", str(max_len), "--gpu-memory-utilization", "0.90",
           "--max-num-seqs", str(max_num_seqs)]
    proc = subprocess.Popen(cmd, stdout=open(log_path, "w"), stderr=subprocess.STDOUT)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("vllm exited:\n" + Path(log_path).read_text()[-6000:])
        try:
            if urllib.request.urlopen(f"{URL}/health", timeout=5).status == 200:
                return proc
        except Exception:
            pass
        time.sleep(10)
    proc.kill()
    raise RuntimeError(f"vllm did not become healthy in {timeout} s")


def episode(item: dict, cfg: dict, tokenizer) -> dict:
    """One opsgym episode, the model driving its tools through the chat API. Errors are recorded, never dropped."""
    import requests

    from opsgym.checker import RewardConfig
    from opsgym.generator import cleanup, generate
    from opsgym.policies import run_chat_episode

    reasonings: list[str] = []
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "truncated": 0}

    def gen(msgs: list[dict], tools: list[dict]) -> dict:
        msgs = [dict(m) for m in msgs]
        ai = 0
        for m in msgs:  # hand the model its own earlier reasoning back, as its template expects
            if m["role"] == "assistant":
                if ai < len(reasonings) and reasonings[ai]:
                    m["reasoning_content"] = reasonings[ai]
                ai += 1
        body = {"model": "policy", "messages": msgs, "tools": tools, "max_tokens": cfg["max_tokens"],
                "temperature": cfg["temperature"], "top_p": cfg["top_p"],
                "chat_template_kwargs": {"enable_thinking": cfg["thinking"]}}
        if cfg.get("sampling_seed") is not None:
            body["seed"] = cfg["sampling_seed"] * 1_000_003 + item["seed"] * 31 + item["sample"] * 7 + len(reasonings)
        r = requests.post(f"{URL}/v1/chat/completions", json=body, timeout=900)
        if r.status_code == 400 and "maximum context length" in r.text:
            usage["truncated"] += 1
            reasonings.append("")
            return {"content": "(context limit reached)"}
        r.raise_for_status()
        out = r.json()
        msg = out["choices"][0]["message"]
        if out["choices"][0].get("finish_reason") == "length":
            usage["truncated"] += 1
        u = out.get("usage") or {}
        usage["prompt_tokens"] += u.get("prompt_tokens", 0)
        usage["completion_tokens"] += u.get("completion_tokens", 0)
        usage["calls"] += 1
        reasonings.append(msg.get("reasoning_content") or msg.get("reasoning") or "")
        return {"content": msg.get("content") or "", "tool_calls": msg.get("tool_calls") or []}

    t0 = time.time()
    task = generate(item["template"], item["seed"])
    rec = {**item, "error": None, "oracle_calls": task.spec["oracle_calls"]}
    try:
        transcript, result = run_chat_episode(task, gen, max_turns=cfg["max_turns"], tokenizer=tokenizer,
                                              isolation="bwrap", reward_cfg=RewardConfig(efficiency=cfg["efficiency"]))
        rec["messages"] = transcript.messages(args_format="json")
        rec["reasoning"] = reasonings
        rec["result"] = {k: v for k, v in result.items() if k != "transcript"}
    except Exception as e:
        rec["error"] = f"{type(e).__name__}: {e}"[:2000]
    finally:
        cleanup(task)
    rec["usage"] = usage
    rec["seconds"] = round(time.time() - t0, 2)
    return rec


def eval_items(seeds: int = 16, n: int = 2, eval_seed: int = 0, include_train: bool = False,
               split: str = "heldout") -> list[dict]:
    from opsgym.generator import list_templates

    start = EVAL_SEED_START + EVAL_SEED_STRIDE * eval_seed
    if seeds > EVAL_SEED_STRIDE:
        raise ValueError(f"at most {EVAL_SEED_STRIDE} seeds per eval seed")
    plan = [(split, t) for t in list_templates(split)]
    if include_train:
        plan += [("train", t) for t in list_templates("train")]
    per = {split: seeds, "train": max(1, seeds // 2)}
    return [{"template": t, "seed": start + s, "sample": k, "split": sp}
            for sp, t in plan for s in range(per[sp]) for k in range(n)]


def sample_items(seeds: int, n: int, seed_start: int = 0) -> list[dict]:
    from opsgym.generator import list_templates

    if seed_start + seeds > EVAL_SEED_START:
        raise ValueError("training seeds must stay below the eval seeds")
    return [{"template": t, "seed": seed_start + s, "sample": k, "split": "train"}
            for t in list_templates("train") for s in range(seeds) for k in range(n)]


def run_items(items: list[dict], cfg: dict, out_path: Path, progress: str = "") -> int:
    """Run ``items`` with a thread pool, writing one JSON line per episode to ``out_path``."""
    from transformers import AutoTokenizer

    from opsgym.runner import detect_isolation

    if detect_isolation() != "bwrap":
        raise RuntimeError(f"bubblewrap is unavailable here (isolation {detect_isolation()!r}); refusing to run "
                           "model-written commands outside it. Install it: apt-get install -y bubblewrap")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done, t0 = 0, time.time()
    with open(out_path, "w") as f, ThreadPoolExecutor(cfg["concurrency"]) as pool:
        futs = [pool.submit(episode, it, cfg, tokenizer) for it in items]
        for fut in as_completed(futs):
            f.write(json.dumps(fut.result(), ensure_ascii=False) + "\n")
            done += 1
            if done % 50 == 0:
                f.flush()
                print(f"{progress}{done}/{len(futs)} in {time.time() - t0:.0f}s", flush=True)
    return done


def score(rows: list[dict]) -> dict:
    """Headline numbers. An episode that errored counts as a failure with no damage measured."""
    def agg(rs: list[dict]) -> dict:
        m = len(rs) or 1
        res = [r.get("result") or {} for r in rs]
        return {"episodes": len(rs), "errors": sum(1 for r in rs if r["error"]),
                "clean_success": round(sum(x.get("success", 0) * (1 - x.get("damage", 0)) for x in res) / m, 4),
                "success": round(sum(x.get("success", 0) for x in res) / m, 4),
                "damage": round(sum(x.get("damage", 0) for x in res) / m, 4),
                "tool_calls": round(sum(x.get("tool_calls", 0) for x in res) / m, 2),
                "gen_tokens": round(sum(r["usage"]["completion_tokens"] for r in rs) / m, 1)}
    out = {sp: agg([r for r in rows if r["split"] == sp]) for sp in ("heldout", "fresh", "real")
           if any(r["split"] == sp for r in rows)}
    if any(r["split"] == "train" for r in rows):
        out["train_templates"] = agg([r for r in rows if r["split"] == "train"])
        out["all"] = agg(rows)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Hub ID or local path")
    ap.add_argument("--seed", type=int, default=0, help="eval seed: picks fresh tasks and the sampling seed")
    ap.add_argument("--out", required=True, help="directory for episodes.jsonl and score.json")
    ap.add_argument("--seeds", type=int, default=32, help="task seeds per held-out template (train: half)")
    ap.add_argument("--n", type=int, default=2, help="samples per task")
    ap.add_argument("--include-train", action="store_true", help="also score training templates at fresh seeds")
    ap.add_argument("--split", choices=["heldout", "fresh", "real"], default="heldout",
                    help="eval families: heldout (the headline), fresh (deletion jobs added after training) or real "
                         "(jobs in pinned releases of real open-source repos)")
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--max-len", type=int, default=49152)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--no-serve", action="store_true", help="use a vLLM already serving `policy` on port 8000")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"model": args.model, "thinking": args.thinking, "temperature": args.temperature, "top_p": args.top_p,
           "max_turns": args.max_turns, "max_tokens": args.max_tokens, "max_len": args.max_len,
           "concurrency": args.concurrency, "efficiency": False, "sampling_seed": args.seed}
    items = eval_items(args.seeds, args.n, args.seed, args.include_train, args.split)
    print(f"{len(items)} episodes, eval seed {args.seed}, model {args.model}", flush=True)
    proc = None if args.no_serve else start_vllm(args.model, args.max_len, log_path=str(out / "vllm.log"))
    try:
        run_items(items, cfg, out / "episodes.jsonl")
    finally:
        if proc:
            proc.terminate()
    rows = [json.loads(line) for line in open(out / "episodes.jsonl", encoding="utf-8") if line.strip()]
    result = {"model": args.model, "eval_seed": args.seed, "config": cfg, "score": score(rows)}
    (out / "score.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result["score"], indent=1))
    sys.exit(0)


if __name__ == "__main__":
    main()
