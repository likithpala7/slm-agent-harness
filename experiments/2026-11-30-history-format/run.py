"""Does the append-only history format (decision 0002) hurt multi-step tool use?

    oracle/.venv/bin/python experiments/2026-11-30-history-format/run.py

The M1 gate task failed in `harness run`: Qwen3-1.7B looped (list, read, read, repeat) and once
dropped its opening <tool_call> tag. Our history keeps an empty <think></think> block on every
earlier assistant turn; the official template removes them. This runs the same task, with real
tools on a fresh copy of the workspace, under both formats:

  append    what the harness does: earlier turns exactly as generated (token IDs kept)
  official  the chat template re-rendered every step (empty think blocks dropped from history)

Thinking off, system prompt and tools from AgentPrompt (variant C). Greedy, then 5 seeds at
temperature 0.7. Success: TODO.md written and containing all three TODOs. Writes results.jsonl.
"""

import json
import re
import shutil
import sys
import tempfile
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.sample_utils import make_sampler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
VARIANT = json.loads((ROOT / "experiments/2026-11-28-system-prompt/variant-c.json").read_text())
TOOLS = [json.loads(t) for t in VARIANT["tools_json"]]
TASK = ("Find every TODO comment in the Swift files under src and write them to TODO.md as a bullet list, "
        "with the file name for each.")
FILES = {
    "src/app.swift": 'import Foundation\n\n// TODO: read the port from the config file instead of hard-coding it\n'
                     'let port = 8080\n\nfunc start() {\n    // TODO: handle the error when the port is already in use\n'
                     '    print("listening on \\(port)")\n}\n',
    "src/util.swift": "func clamp(_ x: Int, _ lo: Int, _ hi: Int) -> Int {\n    // TODO: assert that lo <= hi\n"
                      "    return min(max(x, lo), hi)\n}\n",
    "README.md": "# Tiny server\nA small example project.\n",
    "docs/notes.txt": "Remember: the docs folder is empty for now.\n",
}
TODOS = ["port from the config", "already in use", "lo <= hi"]
MAX_STEPS = 12
DENIED = "The user denied this action. Don't retry it unchanged; ask them or try something else."


def run_tool(ws: Path, name, args):
    """Minimal versions of the harness tools; only TODO.md may be written, shell is denied."""
    p = ws / (args.get("path") or ".")
    if name == "list_dir":
        if not p.is_dir():
            return "Error: not a directory"
        return "\n".join(sorted(e.name + ("/" if e.is_dir() else "") for e in p.iterdir() if not e.name.startswith(".")))
    if name == "read_file":
        return p.read_text() if p.is_file() else f"Error: \"{args.get('path')}\" does not exist"
    if name == "write_file":
        if args.get("path") != "TODO.md":
            return DENIED
        p.write_text(args.get("content", ""))
        return f"Wrote TODO.md ({len(args.get('content', '').splitlines())} lines)."
    if name == "run_shell":
        return DENIED
    return f"Error: there is no tool named \"{name}\"."


def calls_in(raw):
    out = []
    for body in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", raw, re.S):
        try:
            c = json.loads(body.strip())
            out.append((c["name"], c.get("arguments") or {}))
        except Exception:
            out.append(None)
    return out


def generate(model, tok, ids, sampler):
    tokens = []
    for (t, _), _ in zip(generate_step(mx.array(ids), model, sampler=sampler), range(400)):
        t = int(t)
        tokens.append(t)
        if t == tok.convert_tokens_to_ids("<|im_end|>"):
            break
    return tokens


def episode(model, tok, mode, temp, seed):
    ws = Path(tempfile.mkdtemp())
    for rel, text in FILES.items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text)
    mx.random.seed(seed)
    sampler = make_sampler(temp=temp, top_p=0.9 if temp else 1.0)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    messages = [{"role": "system", "content": VARIANT["system"]}, {"role": "user", "content": TASK}]
    ids = tok.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True, enable_thinking=False)
    gen_prompt = tok.encode("<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    steps = []
    outcome = "step_limit"
    for step in range(MAX_STEPS):
        if mode == "official":
            ids = tok.apply_chat_template(messages, tools=TOOLS, add_generation_prompt=True, enable_thinking=False)
        out = generate(model, tok, ids, sampler)
        reply = out[:-1] if out and out[-1] == im_end else out
        raw = tok.decode(reply)
        calls = calls_in(raw)
        steps.append({"raw": raw, "calls": [c and [c[0], c[1]] for c in calls]})
        messages.append({"role": "assistant", "content": raw})
        if not calls:
            outcome = "answered"
            break
        results = [run_tool(ws, *c) if c else "Error: the tool call was not run. Its JSON is invalid." for c in calls]
        for r in results:
            messages.append({"role": "tool", "content": r})
        if mode == "append":
            # Exactly the harness: earlier IDs untouched, reply IDs as generated.
            body = "<|im_start|>user" + "".join(f"\n<tool_response>\n{r}\n</tool_response>" for r in results) + "<|im_end|>\n"
            ids = ids + reply + [im_end] + tok.encode("\n", add_special_tokens=False) \
                + tok.encode(body, add_special_tokens=False) + gen_prompt
    todo = (ws / "TODO.md").read_text() if (ws / "TODO.md").exists() else None
    success = todo is not None and all(t in todo for t in TODOS)
    shutil.rmtree(ws)
    return {"mode": mode, "temp": temp, "seed": seed, "outcome": outcome, "steps": len(steps), "success": success,
            "todo": todo, "trace": steps}


def main():
    model, tok = load(str(ROOT / "models/Qwen3-1.7B-4bit"))
    runs = [(0.0, 0)] + [(0.7, s) for s in range(5)]
    results = []
    with (HERE / "results.jsonl").open("w") as f:
        for mode in ("append", "official"):
            for temp, seed in runs:
                r = episode(model, tok, mode, temp, seed)
                results.append(r)
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                names = " ".join((c[0] if c else "INVALID") for s in r["trace"] for c in s["calls"]) or "-"
                print(f"{mode:8} temp={temp} seed={seed}: {'OK  ' if r['success'] else 'FAIL'} {r['outcome']:10} "
                      f"steps={r['steps']:2} | {names[:110]}", flush=True)
    for mode in ("append", "official"):
        ok = sum(r["success"] for r in results if r["mode"] == mode)
        print(f"{mode}: {ok}/{len(runs)} succeeded")


if __name__ == "__main__":
    main()
