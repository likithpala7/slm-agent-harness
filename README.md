# SLM Agent Harness

[![tests](https://github.com/likithpala7/slm-agent-harness/actions/workflows/tests.yml/badge.svg)](https://github.com/likithpala7/slm-agent-harness/actions/workflows/tests.yml)
![Swift 6](https://img.shields.io/badge/Swift-6-orange) ![Apple Silicon](https://img.shields.io/badge/runs%20on-Apple%20Silicon-lightgrey)

**An on-device coding-assistant harness, written from scratch in Swift, that makes a 1.7B-parameter model useful
for real work on a folder of files. It runs entirely on an 8 GB MacBook Air.**

No agent frameworks and no inference library: the Qwen3 forward pass, KV cache, sampler, prompt renderer, tool-call
parser, agent loop and tools are all written here. The model runs on the Mac's GPU through
[MLX](https://github.com/ml-explore/mlx-swift).

![Demo: a question answered with read_file, a typo fixed with a diff and approval, and the todo-report workflow](docs/demo/demo.gif)

*Real-time recording of the 1.7B model on the MacBook Air ([how it's made](docs/demo/README.md)).*

```
› Fix the typo 'teh' in README.md (it should be 'the'), without changing anything else.
→ edit_file {"path": "README.md", "old_text": "teh", "new_text": "the"}

? Write README.md (changes an existing file)
  │ -The quick brown fox jumps over teh lazy dog.
  │ +The quick brown fox jumps over the lazy dog.
  approve? [y/N] y
  ✓ approved
← ok: Wrote README.md (4 lines).
The typo in `README.md` has been fixed.
  [2 steps · 1 call · 59 tokens out, 94% of prompt reused · 1.6 s]
```

## The problem
Small models are fast, private and cheap, but as agents they fall apart. They emit malformed tool calls, loop on the
same call, announce actions without taking them, and lose track of multi-step plans. This project asks how far a
**harness** can close that gap without swapping in a bigger model, and it measures every attempt.

## Results
Qwen3-1.7B (4-bit) on an M2 MacBook Air with 8 GB. The eval has 28 tasks, each run in 3 phrasings in a throwaway
workspace and checked by code. *Check* tasks were written blind and never used for tuning.

| Mode | Tune | Check |
|---|---|---|
| Code-defined workflows | **9/9** | **9/9** |
| Q&A about the folder | 18/27 | 8/12 |
| Precise edits | 7/15 | 4/12 |
| *(the workflow jobs, given to the open agent loop)* | *3/9* | *0/9* |

| Inference | Qwen3-1.7B | Qwen3-0.6B |
|---|---|---|
| Decode speed | 60–71 tok/s (bandwidth ceiling ≈ 100) | 107 tok/s |
| Peak memory | ≈ 960 MB | ≈ 390 MB |
| Prompt reused from the KV cache, after the first step | typically 90%+ | |

## Architecture
```mermaid
flowchart LR
    CLI["harness CLI<br/>chat · run · workflow"] --> Loop
    CLI --> WF
    subgraph AgentKit["AgentKit (no ML dependency)"]
        Loop["Agent loop<br/>repeat guard · answer-only turn<br/>context budget · cancellation"]
        WF["Workflows<br/>steps in code, model makes<br/>one narrow decision at a time"]
        Render["Qwen3 prompt renderer"]
        Parse["Tool-call parser<br/>12-rule repair ladder"]
        Tools["Tools: read · list · search<br/>edit · write · shell<br/>workspace fence + approvals"]
    end
    Loop --> Render --> Backend
    Backend -- raw text --> Parse --> Loop
    Loop --> Tools
    WF --> Backend
    WF --> Tools
    subgraph Backends
        Backend{{"ModelBackend"}}
        Local["LocalBackend<br/>exact token IDs, KV-cache reuse"]
        Server["mlx_lm.server<br/>(raw /v1/completions)"]
    end
    Backend --> Local --> IK["InferenceKit<br/>Qwen3 forward pass · KV cache<br/>sampler · generate loop"] --> MLX["MLX / Metal GPU"]
    Backend --> Server
```

Every step emits a typed event, so a run can be printed live, written to a JSONL trace, or graded by the eval with no
extra code.

## Engineering highlights
- **An inference engine written by hand, checked against the reference.** The Qwen3 model (RMSNorm, RoPE,
  grouped-query attention, SwiGLU, 4-bit layers), a preallocated KV cache with trimming, and top-p/top-k sampling are
  all implemented in this repo. Golden tests show greedy output equals Python mlx-lm's token for token for up to 64
  tokens, and seeded sampling matches too. Getting there meant finding that Xcode's default Metal fast-math changes
  RoPE's `sin`/`cos` enough to drift from the reference ([decision 0001](docs/decisions/0001-metal-fast-math.md)).
- **Prompts the cache can reuse.** The official Qwen3 chat template rewrites history (it strips earlier `<think>`
  blocks), which breaks prefix caching. The harness renders prompts itself and keeps the model's own token IDs for
  each reply. Each agent step then reuses the cached prefix and only processes the new tool results.
- **Repairing what small models emit.** A parser with 12 targeted repairs (missing tags, Python literals, trailing
  commas, arguments as a string, and more), each one taken from a real failure in a trace. Every repair is shown
  to the user, and a repaired write or shell command is shown in its repaired form before approval.
- **Taking structure away from the model.** The biggest win came from moving multi-step jobs into code. In a
  workflow the harness owns the steps, and the model answers one narrow question in a fresh prompt ("describe this
  file in one sentence"; "Added, Fixed or Changed?"). The same jobs went from **3/18 to 18/18**.
- **Measured, including what didn't work.** Over ten recorded experiments ([experiments/](experiments/)), each with its
  question, setup, results and decision. Two ideas that *didn't* help were kept as findings rather than deleted:
  forcing the tool choice with log-probability scoring, and fewer tools per mode. The pattern across all of them: a
  1.7B reliably fills in one step and unreliably plans a sequence.
- **Systems bugs found by measuring.**
  - Every shell command started with SIGTERM blocked, inherited from a libdispatch thread's signal mask, so every
    stop waited for SIGKILL.
  - On macOS, `poll()` reports terminals as ready, then blocks.

  Both were found by driving the real CLI in a pseudo-terminal and timing it ([walkthrough](docs/learn/17-cancellation.md)).
- **Safe by default.** Reads are free inside the workspace, with symlinks resolved and escapes refused. Writes show a
  diff and ask. Shell commands always ask, run in their own process group with a timeout, and are fully stopped on
  Ctrl-C.

## Try it
Needs an Apple Silicon Mac, Xcode with the Metal Toolchain (see [Setup](#setup)), and about 1.3 GB for the models.
```
make models                   # Qwen3 0.6B + 1.7B, 4-bit (pinned revisions)
make build
H=./build/Build/Products/Release/harness

$H chat --workspace .         # talk to the agent; /help, /prompt shows exactly what the model sees
$H run --workspace ~/proj "What does notes.txt say?"
$H workflow docs-index --workspace . --folder docs/learn
$H workflow changelog --workspace .
```
Writes and shell commands ask first (`y/N`). Ctrl-C stops a run cleanly. Every step goes to a JSONL trace.

**Tests:** `make test-agent` runs 135 tests with no GPU or model (this is what CI runs). `make test-inference` and
`make test-backend` run the golden and backend tests on the GPU. `make eval` runs the agent eval
([docs/testing.md](docs/testing.md)).

## Repository map
| Path | What's there |
|---|---|
| `Packages/InferenceKit` | Model loading, Qwen3 forward pass, KV cache, sampler, generate loop |
| `Packages/AgentKit` | Renderer, parser and repair, tools, agent loop, context budget, workflows (no MLX, so tests run anywhere) |
| `Packages/LocalBackend` | Connects the two: exact token IDs, cache reuse, move scoring |
| `Apps/harness` | The CLI |
| `evals/` | Tasks, runner, trace viewer |
| `experiments/` | One folder per experiment: question, setup, raw results, decision |
| `docs/learn/` | 18 walkthroughs, one per layer, from the toolchain to cancellation |
| `docs/decisions/` | Design decisions and why ([scope](docs/decisions/0005-scope.md), [append-only prompts](docs/decisions/0002-append-only-prompt.md), ...) |
| [`docs/status.md`](docs/status.md) | Where the project stands, and known weak spots |

## Limitations and next steps
- Edits are the weakest mode, at 4/12 on the blind check split. The next step is moving common edits into workflows.
- `run_shell` asks before every command, but nothing isolates it yet. A Seatbelt sandbox (no network, writes only in
  the workspace) is the planned fix.
- No benchmark harness yet: the speed figures are single measurements.
- macOS and Apple Silicon only, by design.

## Setup
Needs Apple Silicon, Xcode 27.2 (26.6 also worked), and the Metal Toolchain. After installing or updating Xcode:
```
sudo /Applications/Xcode.app/Contents/Developer/usr/bin/xcodebuild -license accept
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -downloadComponent MetalToolchain
make spike
```
The full path matters: if the system's default developer directory is the Command Line Tools, `sudo` doesn't pass on
`DEVELOPER_DIR`. Always build through `make`: it sets `MTL_FAST_MATH=NO`, without which results drift from the
reference.

The Python environment is for development only. It downloads models (`make models`), creates golden fixtures, and runs
the eval. It needs Python 3.11+:
```
conda create -y -p oracle/.venv python=3.12      # or: python3.12 -m venv oracle/.venv
oracle/.venv/bin/python -m pip install -r oracle/requirements.txt
```

## License
MIT. See [LICENSE](LICENSE).
