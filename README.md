# Local Agent Harness

A Mac-native agent harness written from scratch in Swift. See `PROJECT_BRIEF.md` for the goal and
`docs/learn/` for walkthroughs.

**Status:** M0b done. A hand-written Qwen3 runs locally and matches the Python oracle exactly, through
greedy and seeded sampling. Next: M1, the agent loop.

```
make build
./build/Build/Products/Release/harness generate "In two sentences, why is the sky blue?"
./build/Build/Products/Release/harness generate --help
```

Always build through `make`: it sets `MTL_FAST_MATH=NO`, without which results drift from the oracle
(`docs/decisions/0001-metal-fast-math.md`).

## Setup
Needs Apple Silicon, Xcode 27.2 (26.6 also worked), and the Metal Toolchain. After installing or updating Xcode:
```
sudo /Applications/Xcode.app/Contents/Developer/usr/bin/xcodebuild -license accept
DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcodebuild -downloadComponent MetalToolchain
make spike
```
The full path matters: the system default developer directory here is the Command Line Tools, and `sudo`
doesn't pass on `DEVELOPER_DIR`.

Oracle (dev only; needs Python 3.11+, created here with 3.12):
```
conda create -y -p oracle/.venv python=3.12
oracle/.venv/bin/python -m pip install -r oracle/requirements.txt
```
