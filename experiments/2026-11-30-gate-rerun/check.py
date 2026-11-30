"""Grades one gate run: TODO.md must hold all three TODO texts and both file names."""
import json
import sys
from pathlib import Path

ws, trace, pp, seed, history = Path(sys.argv[1]), sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
todo = (ws / "TODO.md").read_text() if (ws / "TODO.md").exists() else None
needed = ["port from the config file", "already in use", "lo <= hi", "app.swift", "util.swift"]
events = [json.loads(l)["event"] for l in open(trace)]
fin = next(e["runFinished"] for e in events if "runFinished" in e)
calls = [e["callParsed"]["call"] for e in events if "callParsed" in e]
print(json.dumps({
    "history": history, "presence_penalty": pp, "seed": seed,
    "reused_pct": round(100 * fin["stats"]["reusedPromptTokens"] / max(1, fin["stats"]["promptTokens"])),
    "success": todo is not None and all(n in todo for n in needed),
    "wrote_todo": todo is not None,
    "missing": [n for n in needed if todo is None or n not in todo],
    "outcome": next(iter(fin["outcome"])),
    "steps": fin["stats"]["steps"], "calls": fin["stats"]["calls"],
    "invalid": fin["stats"]["invalid"], "repaired": fin["stats"]["repaired"], "denied": fin["stats"]["denied"],
    "sequence": " ".join(c.get("name") or "INVALID" for c in calls),
    "todo": todo,
}))
