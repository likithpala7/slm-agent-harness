"""Grades one gate run from its workspace and trace; prints one JSON line.

Success: TODO.md in the workspace root contains all three TODO texts and both file names.
    oracle/.venv/bin/python evals/gate/check.py <workspace> <trace.jsonl> <label> <seed>
"""
import json
import sys
from pathlib import Path

ws, trace, label, seed = Path(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
NEEDED = ["port from the config file", "already in use", "lo <= hi", "app.swift", "util.swift"]
todo = (ws / "TODO.md").read_text() if (ws / "TODO.md").exists() else None
events = [json.loads(line)["event"] for line in open(trace)]
fin = next(e["runFinished"] for e in events if "runFinished" in e)
calls = [e["callParsed"]["call"] for e in events if "callParsed" in e]
stats = fin["stats"]
print(json.dumps({
    "label": label, "seed": seed,
    "success": todo is not None and all(n in todo for n in NEEDED),
    "wrote_todo": todo is not None,
    "missing": [n for n in NEEDED if todo is None or n not in todo],
    "outcome": next(iter(fin["outcome"])),
    "steps": stats["steps"], "calls": stats["calls"], "invalid": stats["invalid"],
    "repaired": stats["repaired"], "denied": stats["denied"],
    "reused_pct": round(100 * stats["reusedPromptTokens"] / max(1, stats["promptTokens"])),
    "seconds": round(stats["seconds"], 1),
    "sequence": " ".join(c.get("name") or "INVALID" for c in calls),
    "todo": todo,
    "trace": trace,
}))
