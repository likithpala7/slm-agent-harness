"""Runs the eval tasks through `harness chat` and grades them.

    oracle/.venv/bin/python evals/run.py --label baseline --seeds 3
    oracle/.venv/bin/python evals/run.py --label guard --seeds 3 --split tune -- --no-repeat-guard
    make eval LABEL=baseline SEEDS=3 ARGS="--temp 0"

Each task (evals/tasks/*.json) has a "mode" (qa, edit or workflow, decision 0005) and a "split".
It gets a fresh workspace per seed, built from its "files" (and "commits", a git history, if any). Its
"messages" (or each of its "variants", alternative phrasings) are typed into `harness chat` one by one, as a user would. Writes are approved only for
the task's "allow_write" paths; with no terminal, everything else that needs approval is denied.
The checks grade the last message's run (and the workspace afterwards). A run passes if every
check passes.

Tasks have a "split": "tune" tasks may shape harness changes; "check" tasks only confirm that a
change generalizes (the lesson from experiments/2026-11-28-system-prompt, where tuning and
grading on the same tasks picked a prompt that later failed).

Results: evals/results/<label>.jsonl (one line per run). Traces: traces/eval-<label>-<task>-s<seed>.jsonl.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
HARNESS = ROOT / "build/Build/Products/Release/harness"


def norm_path(p):
    p = (p or ".").strip()
    while p.startswith("./"):
        p = p[2:]
    return p.rstrip("/") or "."


def last_run(events):
    """Events of the last message's run (after the last runStarted)."""
    starts = [i for i, e in enumerate(events) if "runStarted" in e]
    return events[starts[-1]:] if starts else []


def grade(task, ws: Path, events):
    run = last_run(events)
    fin = next((e["runFinished"] for e in run if "runFinished" in e), None)
    outcome = fin["outcome"] if fin else {"missing": True}
    answer = outcome.get("answered", {}).get("_0", "") if isinstance(outcome, dict) else ""
    calls = [e["callParsed"]["call"] for e in run if "callParsed" in e]
    used = [c for c in calls if c.get("name")]

    def args(c):
        try:
            return json.loads(c.get("arguments") or "{}")
        except json.JSONDecodeError:
            return {}

    def file(path):
        f = ws / path
        return f.read_text() if f.is_file() else None

    failures = []
    for check in task["checks"]:
        t = check["type"]
        ok = True
        if t == "outcome":
            ok = next(iter(outcome)) == check["is"]
        elif t == "answer_contains":
            low = answer.lower()
            if "all" in check:
                ok = all(s.lower() in low for s in check["all"])
            if "any" in check:
                ok = ok and any(s.lower() in low for s in check["any"])
        elif t == "answer_not_contains":
            low = answer.lower()
            ok = not any(s.lower() in low for s in check["any"])
        elif t == "called":
            ok = any(c["name"] == check["tool"] for c in used)
        elif t == "max_calls":
            ok = len(calls) <= check["n"]
        elif t == "first_call":
            ok = bool(calls) and calls[0].get("name") == check["tool"] and all(
                norm_path(str(args(calls[0]).get(k))) == norm_path(str(v)) if k == "path" else args(calls[0]).get(k) == v
                for k, v in check.get("args", {}).items())
        elif t == "file_contains":
            text = file(check["path"])
            ok = text is not None and all(s in text for s in check["all"])
        elif t == "file_not_contains":
            text = file(check["path"])
            ok = text is not None and not any(s in text for s in check["any"])
        elif t == "file_contains_any_each":
            text = (file(check["path"]) or "").lower()
            ok = all(any(w.lower() in text for w in group) for group in check["groups"])
        elif t == "file_order":
            text = file(check["path"]) or ""
            a, b = text.find(check["first"]), text.find(check["then"])
            ok = 0 <= a < b
        else:
            raise ValueError(f"unknown check type {t}")
        if not ok:
            failures.append(t + (f" {check.get('path') or check.get('tool') or ''}".rstrip()))

    stats = fin["stats"] if fin else {}
    return {
        "passed": not failures,
        "failed_checks": failures,
        "outcome": next(iter(outcome)),
        "answer": answer[:300],
        "calls": " ".join(c.get("name") or "INVALID" for c in calls),
        "steps": stats.get("steps"), "invalid": stats.get("invalid"), "repaired": stats.get("repaired"),
        "denied": stats.get("denied"), "repeats_blocked": stats.get("repeatsBlocked"),
        "answer_only_turns": stats.get("answerOnlyTurns"), "writes_held": stats.get("writesHeld"),
        "seconds": round(stats.get("seconds", 0), 1),
        "generated_tokens": stats.get("generatedTokens"),
    }


def run_one(task, variant, seed, label, harness_args, use_workflow=False):
    ws = ROOT / "build/eval-ws" / task["id"]  # fixed path: the path is part of the system prompt
    shutil.rmtree(ws, ignore_errors=True)
    for rel, text in task["files"].items():
        (ws / rel).parent.mkdir(parents=True, exist_ok=True)
        (ws / rel).write_text(text)
    if task.get("commits"):
        git = ["git", "-C", str(ws), "-c", "user.name=eval", "-c", "user.email=eval@example.invalid"]
        subprocess.run(["git", "init", "-q", str(ws)], check=True)
        subprocess.run(git + ["add", "-A"], check=True)
        subprocess.run(git + ["commit", "-q", "-m", "Initial commit"], check=True)
        for c in task["commits"]:
            for rel, text in c["files"].items():
                (ws / rel).parent.mkdir(parents=True, exist_ok=True)
                (ws / rel).write_text(text)
            subprocess.run(git + ["add", "-A"], check=True)
            subprocess.run(git + ["commit", "-q", "-m", c["message"]], check=True)
    trace = ROOT / f"traces/eval-{label}-{task['id']}-v{variant}-s{seed}.jsonl"
    trace.parent.mkdir(exist_ok=True)
    if use_workflow:
        cmd = [str(HARNESS), "workflow", task["workflow"], "--workspace", str(ws), "--trace", str(trace),
               "--seed", str(seed)] + task.get("workflow_args", [])
    else:
        cmd = [str(HARNESS), "chat", "--workspace", str(ws), "--trace", str(trace), "--seed", str(seed),
               "--max-steps", str(task.get("max_steps", 12))]
    for path in task.get("allow_write", []):
        cmd += ["--allow-write", path]
    if not use_workflow:
        cmd += task.get("args", [])
    cmd += harness_args
    stdin = "".join(m + "\n" for m in variants(task)[variant]) + "/quit\n"
    try:
        subprocess.run(cmd, input=stdin, text=True, capture_output=True, timeout=900, cwd=ROOT)
    except subprocess.TimeoutExpired:
        return {"passed": False, "failed_checks": ["timeout"], "outcome": "timeout"}
    events = [json.loads(line)["event"] for line in open(trace)] if trace.exists() else []
    result = grade(task, ws, events)
    result["trace"] = str(trace.relative_to(ROOT))
    return result


def variants(task):
    """The task's phrasings: "variants" (lists of messages), or just its "messages"."""
    return task.get("variants") or [task["messages"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", required=True)
    ap.add_argument("--seeds", type=int, default=1, help="runs per phrasing (seeds often repeat a run exactly; phrasings don't)")
    ap.add_argument("--split", choices=["tune", "check", "all"], default="all")
    ap.add_argument("--mode", choices=["qa", "edit", "workflow", "all"], default="all")
    ap.add_argument("--workflows", action="store_true",
                    help="run workflow-mode tasks through `harness workflow <task.workflow>` instead of the open loop")
    ap.add_argument("--profiles", action="store_true",
                    help="give each task its mode's tool profile (qa -> qa, edit and workflow -> edit); measured worse, see experiments/2026-12-03-tool-profiles")
    ap.add_argument("--tasks", help="comma-separated task ids (default: all in the split)")
    ap.add_argument("harness_args", nargs="*", help="after --: extra `harness chat` flags")
    a = ap.parse_args()

    tasks = [json.loads(p.read_text()) for p in sorted((HERE / "tasks").glob("*.json"))]
    if a.split != "all":
        tasks = [t for t in tasks if t["split"] == a.split]
    if a.mode != "all":
        tasks = [t for t in tasks if t["mode"] == a.mode]
    if a.tasks:
        wanted = set(a.tasks.split(","))
        tasks = [t for t in tasks if t["id"] in wanted]
    if not HARNESS.exists():
        sys.exit("build the harness first: make build")

    out_path = HERE / "results" / f"{a.label}.jsonl"
    out_path.parent.mkdir(exist_ok=True)
    rows = []
    with out_path.open("w") as out:
        for task in tasks:
          for v in range(len(variants(task))):
            for seed in range(a.seeds):
                profile = ["--profile", "qa" if task["mode"] == "qa" else "edit"] if a.profiles else []
                via_workflow = a.workflows and task["mode"] == "workflow"
                if via_workflow and v > 0:
                    continue  # a workflow takes options, not phrasings: one run per seed
                r = run_one(task, v, seed, a.label, profile + a.harness_args, use_workflow=via_workflow)
                r.update({"label": a.label, "task": task["id"], "mode": task["mode"], "split": task["split"], "seed": seed,
                          "variant": v, "harness_args": a.harness_args})
                rows.append(r)
                out.write(json.dumps(r, ensure_ascii=False) + "\n")
                out.flush()
                mark = "PASS" if r["passed"] else "fail"
                why = "" if r["passed"] else "  missing: " + ", ".join(r["failed_checks"])
                print(f"{task['id']:24} v{v} s{seed} {mark}  {r.get('outcome', ''):20} {r.get('calls', '')[:50]:50}{why}",
                      flush=True)
    summarize(rows, a.label)
    print(f"results: {out_path.relative_to(ROOT)}")


def summarize(rows, label):
    print(f"\n{label}: passes per task")
    for mode in ("qa", "edit", "workflow"):
        for split in ("tune", "check"):
            rs = [r for r in rows if r.get("mode") == mode and r["split"] == split]
            for task in sorted({r["task"] for r in rs}):
                tr = [r for r in rs if r["task"] == task]
                print(f"  {mode:8} {split:5} {task:24} {sum(r['passed'] for r in tr)}/{len(tr)}")
    print(f"\n{label}: totals")
    print(f"  {'':8} {'tune':>7} {'check':>7}")
    for mode in ("qa", "edit", "workflow"):
        cells = []
        for split in ("tune", "check"):
            rs = [r for r in rows if r.get("mode") == mode and r["split"] == split]
            cells.append(f"{sum(r['passed'] for r in rs)}/{len(rs)}" if rs else "-")
        print(f"  {mode:8} {cells[0]:>7} {cells[1]:>7}")
    print(f"  {'all':8} {sum(r['passed'] for r in rows if r['split'] == 'tune')}/{sum(r['split'] == 'tune' for r in rows):<5} "
          f"{sum(r['passed'] for r in rows if r['split'] == 'check')}/{sum(r['split'] == 'check' for r in rows)}")


if __name__ == "__main__":
    main()
