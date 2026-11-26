# Local Agent Harness

A Mac-native agent harness written from scratch in Swift. See `PROJECT_BRIEF.md` for the goal and
`docs/learn/` for walkthroughs.

**Status:** M0b in progress. Qwen3 forward pass matches the Python oracle exactly; no KV cache or
generation yet.

Always build through `make`: it sets `MTL_FAST_MATH=NO`, without which results drift from the oracle
(`docs/decisions/0001-metal-fast-math.md`).

## Setup
Needs Apple Silicon, Xcode 26.6, and the Metal Toolchain:
```
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -downloadComponent MetalToolchain
make spike
```

Oracle (dev only; needs Python 3.11+, created here with 3.12):
```
conda create -y -p oracle/.venv python=3.12
oracle/.venv/bin/python -m pip install -r oracle/requirements.txt
```
