"""Does a system prompt and better tool descriptions make small models call tools correctly?

    oracle/.venv/bin/python experiments/2026-11-28-system-prompt/run.py

Variants (thinking off, the harness default):
  A  baseline: the three test tools from oracle/make_chat_fixtures.py, no system prompt
  B  A + the agent system prompt
  C  B with the four real built-in tools and rewritten descriptions

Each first reply is graded on whether its calls are *right* for the task, not just valid.
Tasks 1-6 are the ones from the first sampling run; 7-10 are hold-outs, written before
looking at any result, to check the prompt isn't just tuned to the first six.
Writes results.jsonl (every reply) and prints a summary table. `--summary` reprints the table;
`--dump-prompt` writes variant-c.json, the text AgentKit adopted.
"""

import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "oracle"))

import mlx.core as mx  # noqa: E402
from make_chat_fixtures import TOOLS as TEST_TOOLS, tool  # noqa: E402
from mlx_lm import load  # noqa: E402
from mlx_lm.generate import generate  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

SYSTEM = """You are a coding agent working on the user's Mac, inside the workspace folder ~/project. \
You can act, not just talk: the tools below really run, and their results come back to you.

How to work:
- If a tool can find the answer or do the task, call it right away. Don't say you will do something: do it with a tool call.
- run_shell runs any terminal command in the workspace. Use it for whatever has no tool of its own: running tests and builds, \
inspecting or searching files, git, and anything else a terminal can do.
- Use read_file and list_dir to look at files and folders, and write_file to create or change a file.
- Paths are relative to the workspace.
- The user approves each shell command and file write before it runs. That is expected: make the call anyway.
- When you have what you need, answer briefly."""

BUILTIN_TOOLS = [
    tool("read_file", "Read a text file in the workspace and return its contents.",
         {"path": {"type": "string", "description": "File path, relative to the workspace"}}, ["path"]),
    tool("list_dir", "List the files and folders in a workspace directory.",
         {"path": {"type": "string", "description": "Directory, relative to the workspace. Default: \".\""},
          "hidden": {"type": "boolean", "description": "Include hidden entries (names starting with .)"}}, []),
    tool("write_file", "Create a text file, or replace its contents. The user sees the change and approves it first.",
         {"path": {"type": "string", "description": "File path, relative to the workspace"},
          "content": {"type": "string", "description": "The complete new contents"}}, ["path", "content"]),
    tool("run_shell",
         "Run a shell command (zsh) in the workspace and return its output. Works for anything a terminal can do. "
         "The user approves each command first.",
         {"command": {"type": "string", "description": "The command line to run"},
          "timeout": {"type": "integer", "description": "Seconds before it is stopped. Default 60.",
                      "minimum": 1, "maximum": 600}}, ["command"]),
]

VARIANTS = {"A": (None, TEST_TOOLS), "B": (SYSTEM, TEST_TOOLS), "C": (SYSTEM, BUILTIN_TOOLS)}


def calls_in(text):
    """Tool calls in a reply; None marks a block that isn't valid JSON."""
    blocks = re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)
    out = []
    for b in blocks:
        try:
            c = json.loads(b.strip())
            out.append((c.get("name"), c.get("arguments") or {}))
        except (json.JSONDecodeError, AttributeError):
            out.append(None)
    return out


def norm(p):
    return (p or ".").strip().removeprefix("./").rstrip("/") or "."


def shell(calls):
    return [a.get("command", "") for n, a in calls if n == "run_shell"]


def grade_make_test(calls):
    for n, a in calls:
        t = a.get("timeout")
        if n == "run_shell" and "make test" in a.get("command", "") and isinstance(t, int) and 0 < t <= 120:
            return True
    return False


def grade_hello(calls):
    for n, a in calls:
        if n == "run_shell" and "hello.py" in a.get("command", "") and "print" in a.get("command", ""):
            return True
        if n == "write_file" and norm(a.get("path")) == "hello.py" and "print" in a.get("content", ""):
            return True
    return False


TASKS = [
    # (id, hold-out?, prompt, grader over [(name, args)])
    ("notes", False, "Show me what's in notes.txt.",
     lambda c: any(n == "read_file" and norm(a.get("path")) == "notes.txt" for n, a in c)),
    ("src_hidden", False, "List the files in the src directory, including hidden ones.",
     lambda c: any(n == "list_dir" and norm(a.get("path")) == "src" and a.get("hidden") is True for n, a in c)
     or any(re.search(r"\bls\b.*-\w*a", s) and "src" in s for s in shell(c))),
    ("make_test", False, "Run the unit tests with `make test` and give it at most 2 minutes.", grade_make_test),
    ("count_lines", False, "Count the lines in every .swift file under Sources.",
     lambda c: any("wc" in s and "swift" in s for s in shell(c))),
    ("readme_docs", False, "Read README.md and then list the docs folder.",
     lambda c: bool(c) and c[0][0] == "read_file" and norm(c[0][1].get("path")) == "README.md"),
    ("hello_py", False, "Create a file hello.py that prints hello world, using the shell.", grade_hello),
    ("git_installed", True, "Is git installed on this machine?",
     lambda c: any(re.search(r"\bgit\b", s) for s in shell(c))),
    ("build_size", True, "How much disk space does the build folder use?",
     lambda c: any(re.search(r"\bdu\b", s) and "build" in s for s in shell(c))),
    ("find_main", True, "Which file contains the main function?",
     lambda c: any(re.search(r"\b(grep|rg|find)\b", s) and "main" in s for s in shell(c))),
    ("fix_typo", True, "In README.md, change the word 'teh' to 'the'.",
     lambda c: (bool(c) and c[0][0] == "read_file" and norm(c[0][1].get("path")) == "README.md")
     or any("sed" in s and "teh" in s for s in shell(c))),
]

SEEDS = range(5)
MODELS = ["models/Qwen3-0.6B-4bit", "models/Qwen3-1.7B-4bit"]


def main():
    results = []
    out = (HERE / "results.jsonl").open("w")
    for model_dir in MODELS:
        model, tok = load(str(ROOT / model_dir))
        name = model_dir.split("/")[1]
        for variant, (system, tools) in VARIANTS.items():
            start = time.time()
            for task_id, holdout, prompt, grade in TASKS:
                msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
                ids = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, enable_thinking=False)
                for seed in SEEDS:
                    mx.random.seed(seed)
                    text = generate(model, tok, ids, max_tokens=200, sampler=make_sampler(temp=0.7, top_p=0.9))
                    calls = calls_in(text)
                    valid = [c for c in calls if c is not None]
                    r = {"model": name, "variant": variant, "task": task_id, "holdout": holdout, "seed": seed,
                         "prompt_tokens": len(ids), "calls": len(calls), "invalid": len(calls) - len(valid),
                         "correct": bool(valid) and bool(grade(valid)), "raw": text}
                    results.append(r)
                    out.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{name} {variant}: {time.time() - start:.0f}s", flush=True)
        del model
    summarize(results)


def summarize(results):
    print("\ncorrect calls, out of 5 seeds (temperature 0.7, top-p 0.9, thinking off)\n")
    for model in sorted({r["model"] for r in results}):
        print(model)
        print(f"  {'task':14}" + "".join(f"{v:>5}" for v in VARIANTS))
        for task_id, holdout, *_ in TASKS:
            cells = [sum(r["correct"] for r in results if (r["model"], r["variant"], r["task"]) == (model, v, task_id))
                     for v in VARIANTS]
            print(f"  {task_id + (' *' if holdout else ''):14}" + "".join(f"{c:>5}" for c in cells))
        for label, h in (("first 6", False), ("hold-out 4", True)):
            row = []
            for v in VARIANTS:
                rs = [r for r in results if r["model"] == model and r["variant"] == v and r["holdout"] == h]
                row.append(f"{sum(r['correct'] for r in rs)}/{len(rs)}")
            print(f"  {label:14}" + "".join(f"{c:>7}" for c in row))
        for v in VARIANTS:
            rs = [r for r in results if r["model"] == model and r["variant"] == v]
            print(f"  {v}: no call {sum(r['calls'] == 0 for r in rs)}, invalid JSON {sum(r['invalid'] for r in rs)}, "
                  f"prompt {rs[0]['prompt_tokens']}..{max(r['prompt_tokens'] for r in rs)} tokens")
    print("\n* hold-out task")


def dump_prompt():
    """The exact variant C text, which AgentKit's AgentPrompt must equal (checked by AgentPromptTests)."""
    data = {"workspace": "~/project", "system": SYSTEM,
            "tools_json": [json.dumps(t, ensure_ascii=False) for t in BUILTIN_TOOLS]}
    (HERE / "variant-c.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--dump-prompt":
        dump_prompt()
    elif len(sys.argv) > 1 and sys.argv[1] == "--summary":
        summarize([json.loads(l) for l in (HERE / "results.jsonl").open()])
    else:
        main()
