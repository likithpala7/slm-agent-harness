# Testing the harness yourself

From "is the code right" to "does a small model succeed as an agent". All commands run from the repo
root. Close Chrome before the model-heavy ones: two models, or a model plus a big browser, push an 8 GB Mac into swap.

## 1. Unit and golden tests: is the code right?
```
make test-agent       # AgentKit: JSON, renderer, parser and repairs, tools, workspace fence, loop (~5 s, no model)
make test-inference   # InferenceKit: our Qwen3 vs the Python reference, token for token (~1 min, needs models/)
make test-backend     # LocalBackend: cache reuse, prompt tokens vs the official template (~15 s)
make test             # all three
```
These are pass/fail. `make test-inference` and `make test-backend` print little because of `-quiet`; a non-zero exit
code means a failure. To see each test, run the `xcodebuild` line from the Makefile without `-quiet`.

Optional, against a real `mlx_lm.server` (decision 0003):
```
make serve MODEL=models/Qwen3-0.6B-4bit                  # terminal 1
HARNESS_SERVER=http://127.0.0.1:8080 make test-agent     # terminal 2
```

## 2. Talk to the agent: `harness chat`
```
make build
./build/Build/Products/Release/harness chat --workspace .
```
A conversation in the terminal, through the real harness: the same agent loop, tools, approvals and backend as
`harness run`, with the conversation kept between messages. You see the model's output as it streams (reasoning
dimmed), every tool call (`→`) and result (`←`), an approval prompt for writes and shell commands, and after each
reply a line like `[3 steps · 2 calls · 41 tokens out, 88% of prompt reused · 4.1 s]`.

Commands inside the chat:

| Command | Shows |
|---|---|
| `/prompt` | the exact text the model will see next: system prompt, tool schemas, the whole conversation |
| `/history` | the conversation, one line per message |
| `/tools` | the tools and their schemas |
| `/stats` | totals: model turns, tool calls, tokens, cache reuse, current conversation size |
| `/trace` | where the session's JSONL trace is (read it with `make trace TRACE=...`) |
| `/reset` | a new conversation, without reloading the model |
| `/quit` | leave (also Ctrl-D). Ctrl-C stops a reply in progress |

All of `harness run`'s flags work (`--thinking`, `--history`, `--temp`, `--model`, `--server`, ...), plus
**`--system-file`** to try your own system prompt. Start from a copy of `evals/prompts/system-default.txt`, the
built-in one; `{workspace}` in it becomes the folder path.
```
cp evals/prompts/system-default.txt /tmp/my-system.txt     # edit it, then:
./build/Build/Products/Release/harness chat --workspace . --system-file /tmp/my-system.txt
```

**Something to try first:** ask it to read a file and summarize it. Today the 1.7B reads the file, then keeps calling
tools instead of answering. Isolated with `harness generate --raw`: with the built-in system prompt it made another call
in 4 of 4 tries; with no system prompt it summarized in 2 of 4. The built-in prompt was picked by an experiment that
graded only the *first* reply (`experiments/2026-11-28-system-prompt/`), which rewards calling tools eagerly. A
multi-step agent also needs to stop. One added line ("reply in plain text once you have what you need; never repeat a
call") did not fix it.

## 3. Try one task by hand
```
make build
make gate-workspace DIR=/tmp/gate-ws
./build/Build/Products/Release/harness run --workspace /tmp/gate-ws "$(cat evals/gate/task.txt)"
```
You'll see each step: the model's output (dimmed), the calls (`→`), results (`←`), and an approval prompt for every
write and shell command. Answer `y` or `n` and watch how the model reacts. Ctrl-C stops the run cleanly.

Things to vary (`harness run --help` lists all):

| Flag | What it changes |
|---|---|
| `--history as-generated` | the old history format (decision 0002); the 1.7B loops with it |
| `--temp 0`, `--top-k 0` | greedy decoding; Qwen recommends against it |
| `--presence-penalty 1.5` | Qwen's suggestion against repetition |
| `--thinking --max-tokens 2048` | lets the model reason first (slower, uses more context) |
| `--model models/Qwen3-0.6B-4bit` | the smaller model |
| `--max-steps 6` | shorter runs |
| `--allow-write PATH`, `--allow-command CMD` | approve exact matches without asking |
| `--server http://127.0.0.1:8080` | use `make serve` instead of the in-process model |

Write your own small tasks too. Keep them **unambiguous**: "write TODO.md" was read as `src/TODO.md` 42 times out of 43.

### Prompting the model directly
To see how the model reacts to a prompt you write, without the agent loop around it:
```
./build/Build/Products/Release/harness generate "Explain what a KV cache is in two sentences."     # one chat turn
./build/Build/Products/Release/harness generate --system "Answer in French." "What is 2+2?"
./build/Build/Products/Release/harness generate --raw --file evals/prompts/gate-after-reads.txt   # agent prompt, exact
oracle/.venv/bin/python -m mlx_lm chat --model models/Qwen3-1.7B-4bit                              # back-and-forth chat
```
`evals/prompts/` has editable agent prompts in the exact format `harness run` sends, including the step where the gate
task goes wrong, and ideas for what to change (`evals/prompts/README.md`). `mlx_lm chat` is the Python reference's
chat: the same model, multi-turn, but with no tools, and thinking on by default.

## 4. The gate eval: a pass rate instead of one run
```
make gate LABEL=baseline SEEDS=10                              # current defaults
make gate LABEL=as-gen SEEDS=10 ARGS="--history as-generated"  # one change, compared
make gate LABEL=think SEEDS=5 ARGS="--thinking --max-tokens 2048"
```
Each seed gets a fresh copy of the gate project (`evals/gate/workspace.sh`), runs `harness run` with only `TODO.md`
writable and no terminal (so everything else is denied), and is graded by `evals/gate/check.py`. A run **passes**
only if `TODO.md` contains all three TODO texts and both file names. Output: one line per seed, then a summary.
Results go to `evals/gate/results/<label>.jsonl` (not committed); traces to `traces/gate-<label>-s<seed>.jsonl`.

About 10–30 s per seed with the 1.7B. Notes on reading the numbers:
- **Same seed and same settings give the same run**, so a change in result comes from your change.
- **Seeds often give identical runs** with Qwen's sampling: the model is very confident at tool-call steps, and top-p
  0.8 then leaves one token. 10 seeds aren't 10 independent samples. Vary the task or the settings too.
- The workspace path is part of the system prompt, so `make gate` runs (always in `build/gate-ws`) won't match the
  runs in `experiments/` exactly. Patterns should match; exact runs won't.
- One task is an anecdote. M1.5's 20-task eval is where pass rates become meaningful.

### The eval set (several tasks)
Workflow tasks run through the open loop by default; add the runner's `--workflows` flag to run them through
`harness workflow` instead: `oracle/.venv/bin/python evals/run.py --label wf --mode workflow --seeds 3 --workflows`.
A task can set its own harness flags with `"args"` (e.g. `long-reads` uses `--context-budget 4000`).
`make eval LABEL=mine` runs every task (each in three phrasings) in `evals/tasks/` (each one a JSON file: workspace files, the messages
to type, allowed writes, checks) through `harness chat` and reports passes per task, separately for the **tune** and
**check** splits. Add `ARGS="..."` for harness flags, `SPLIT=tune` for one split. See `docs/learn/11-evals-guard-search.md`.

## 5. Reading what happened
```
make trace TRACE=traces/gate-baseline-s0.jsonl              # step by step
make trace TRACE=traces/gate-baseline-s0.jsonl ARGS=--raw   # plus the model's full output each step
```
What to look for:
- **Which step goes wrong first.** Everything after it usually follows from it.
- **`prompt N (M reused)`**: how much came from the cache. Near 90% is normal; a sudden drop means the prompt changed
  earlier than expected.
- **`repaired:`** and **`invalid call:`**: format problems, and what the repair ladder did about them.
- **`approval: no`**: denied, either by the allowlist or because a repaired call is never auto-approved.

The raw trace is JSON lines; `jq` works on it too:
```
jq -c 'select(.event.callParsed) | .event.callParsed.call | [.name, .arguments]' traces/gate-baseline-s0.jsonl
```

## 6. Reproducing the experiments
Each folder in `experiments/` has a README with the question, setup and results, and a script to rerun it. The
scripts overwrite the committed `results*.jsonl` (restore them with `git checkout experiments/`).

| Experiment | Command | Time |
|---|---|---|
| System prompt A/B/C | `oracle/.venv/bin/python experiments/2026-11-28-system-prompt/run.py` | ~5 min |
| History format, Python simulation | `oracle/.venv/bin/python experiments/2026-11-30-history-format/run.py` | ~5 min |
| Gate re-run, as-generated vs official | `experiments/2026-11-30-gate-rerun/run.sh /tmp/gate-scratch` | ~8 min |

The diagnostic that pinned down the limit (unit 10's write-up) is quick to repeat by hand:
1. Paste both Swift files into `harness generate` and ask for the TODO list. The 1.7B gets all three.
2. Give the same contents to `harness run` and have it write `TODO.md`. It fails.

## Where the small model breaks today
From `docs/learn/10-agent-loop.md`: the 1.7B extracts the TODOs fine in plain chat, but fails when the answer has to go
through a `write_file` call. It writes file names instead, copies the instruction, drops the second file, or breaks the
JSON escaping of code. These are the harness-side levers to test next, each measurable with `make gate`:
- **File contents outside JSON:** a plain text block after the call, so code needs no escaping.
- **Constrained decoding:** only tokens that keep the call valid (performance track item 3).
- **Splitting the task:** have the model state the answer in prose first, then write it.
- **Prompt and tool wording:** e.g. what "with the file name for each" means.
