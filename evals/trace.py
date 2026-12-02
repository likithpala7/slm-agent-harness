"""Prints a `harness run` trace step by step, for reading what the model did.

    oracle/.venv/bin/python evals/trace.py traces/gate-baseline-s0.jsonl
    oracle/.venv/bin/python evals/trace.py traces/gate-baseline-s0.jsonl --raw   (full model output)
"""
import json
import sys

raw_mode = "--raw" in sys.argv
path = next(a for a in sys.argv[1:] if not a.startswith("--"))
for line in open(path):
    event = json.loads(line)["event"]
    kind, e = next(iter(event.items()))
    if kind == "runStarted":
        print(f"task: {e['task']}\nbackend: {e['backend']}\nworkspace: {e['workspace']}")
    elif kind == "stepStarted":
        print(f"\n== step {e['step']} ==  prompt sha256 {e['promptSHA256'][:12]}")
    elif kind == "modelFinished":
        c = e["completion"]; u = c["usage"]
        print(f"model: {u['generatedTokens']} tokens, prompt {u['promptTokens']} ({u['reusedPromptTokens']} reused), {c['finish']}")
        if raw_mode:
            print("  | " + c["raw"].replace("\n", "\n  | "))
    elif kind == "callParsed":
        c = e["call"]
        if c.get("name"):
            rep = f"  repaired: {', '.join(c['repairs'])}" if c["repairs"] else ""
            print(f"call: {c['name']} {c['arguments']}{rep}")
        else:
            print(f"invalid call: {c['error']['message']}\n  wrote: {c['text'][:200]!r}")
    elif kind == "approvalDecided":
        print(f"  approval: {'yes' if e['approved'] else 'no'} ({e['by']})")
    elif kind == "toolFinished":
        r = e["result"]
        first = r["content"].splitlines()[0] if r["content"] else ""
        more = f"  (+{len(r['content']) - len(first)} chars)" if len(r["content"]) > len(first) else ""
        print(f"  -> {r['status']}: {first[:100]}{more}")
    elif kind == "loopMessage":
        print(f"loop: {e['kind']}: {e['text']}")
    elif kind == "runFinished":
        s = e["stats"]
        print(f"\n== finished: {json.dumps(e['outcome'])[:200]}")
        print(f"steps {s['steps']}, calls {s['calls']} (valid {s['validAsWritten']}, repaired {s['repaired']}, "
              f"invalid {s['invalid']}, denied {s['denied']}), nudges {s['nudges']}, {s['seconds']:.1f} s")
