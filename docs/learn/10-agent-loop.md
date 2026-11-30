# 10 — The agent loop and `harness run`

Code: `Packages/AgentKit/Sources/AgentKit/Loop/` (`AgentLoop`, `AgentEvent`, `TraceWriter`, `AllowlistApprover`) and
`Apps/harness/Sources/harness/Run.swift`. Tests: `AgentLoopTests.swift`, driven by a scripted fake model.

## Try it
```
make build
mkdir -p /tmp/ws && echo "buy milk" > /tmp/ws/notes.txt
./build/Build/Products/Release/harness run --workspace /tmp/ws "What does notes.txt say?"
```
Writes and shell commands ask on the terminal (`y/N`). `--allow-write PATH` / `--allow-command CMD` approve exact
matches without asking; without a terminal, everything else is denied. Ctrl-C stops the run cleanly (twice to quit).
Every step goes to `traces/run-<time>.jsonl`.

## One step
```
1. model     backend.complete(transcript)          streams .modelText, then .modelFinished (raw, usage)
2. parse     ToolCallParser.parse(raw, hitTokenLimit:)   .callParsed per call; the raw turn joins the transcript
3. no call?  answer, unless: cut off (outOfTokens), or it only announced an action (one nudge per run)
4. run       each call through ToolRegistry, approvals reported as events; results join the transcript
5. retry     all calls invalid? their errors were the re-prompt. Invalid again next step: stop
```
Stops: answered, step limit (12), repeated invalid calls, out of tokens, cancelled, backend error.

**Events are the interface.** The loop doesn't print anything. It emits `AgentEvent`s, and the CLI, the JSONL trace
and later the daemon (M4) and the UI (M5) all consume the same stream. `ReportingApprover` wraps the user's approver
so each approval request and answer shows up as an event too.

**The nudge.** "Let me read the file." with no call would otherwise end the run with that as the answer.
`announcesAction` is deliberately narrow, and excludes "Let me know if…", which closes many real answers.

**Allowlists never approve repaired calls.** Someone should look at a call the parser had to fix.

## The M1 gate: what happened
Task: *"Find every TODO comment in the Swift files under src and write them to TODO.md…"*, in a small project with
3 TODOs in 2 files, with only `TODO.md` writable.

**The harness worked:** every call valid as written, 90–94% of prompt tokens reused from the cache, ~60 tok/s, clean
stops, and a confused model's repaired writes to the wrong file were never auto-approved.

**The model didn't finish the task:**
- greedy: list, read, read, repeated until the step limit
- sampled (0.7): a call with its opening `<tool_call>` tag missing, which ended the run as an "answer" (parser gap,
  now fixed: `missingOpenTag`)
- thinking on: reasoned in circles to the 1,024-token limit (loop bug, now fixed: `outOfTokens`, not "answered")
- an easier task (summarize two files): got it almost right in one turn, but with a stray `"}` after the JSON,
  then collapsed into 51 identical calls in one turn

### Option 1: fix sampling, then re-run (`experiments/2026-11-30-gate-rerun/`)
- **Sampling.** Qwen's model card recommends temperature 0.7, top-p 0.8, top-k 20 for thinking off, and warns against
  greedy decoding. The sampler gained top-k and presence penalty, matching mlx-lm token for token
  (`qwenRecommendedSamplingMatchesOracle`), and agents now sample with those settings by default. Result on the gate
  task: **no change.** The model is so confident at each tool-call step that top-p 0.8 leaves one token, so 10 seeds
  gave 10 identical runs. Presence penalty 1.5 didn't change them either (the repeated choice is further back than its
  20-token window).
- **History format.** That left the format. Each arm got 10 seeds per round:

  | | reached `write_file` |
  |---|---|
  | as-generated | 0/20, then 0/10: loops |
  | official | 19/20, then 10/10 |

  So the agent now defaults to the official format (decision 0002, revised). It costs 1–2 points of cache reuse.
- **The task wording was ambiguous.** "Write them to TODO.md" sent 42 of 43 writes to `src/TODO.md`, which the
  allowlist denied. Round 2 says "TODO.md in the workspace root".
- **Two smaller fixes from the gate:** stray `"` after a call is now repaired (`extraClosers`), and at most 8 calls run per
  turn.

**Gate status: not passed.** Under the strict check (all three TODOs and both file names), it's 0/10 in round 2. With
the official format the model writes `TODO.md` in 6 of 10 runs: two had both of `app.swift`'s TODOs exactly but
missed `util.swift`; the others listed file names instead of TODOs (one invented).

## Exercises
1. Read `traces/gate-1.jsonl` (the greedy loop). Using `stepStarted.promptSHA256` and `modelFinished.usage`, show
   that each step's prompt extends the previous one. Where does the model's behaviour first repeat exactly?
2. `AgentLoop.announcesAction` will misfire on some answer. Write one, add it to the test table, and decide: fix the
   pattern, or accept one wasted turn?
3. The easier task's first turn wrote `SUMMARY.md` before the read results came back. What could the loop do when a
   single turn both reads and writes? (Hint: think about what the model knew when it wrote the content.)
