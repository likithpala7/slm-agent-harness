# Xcode is selected per command, so the global `xcode-select` is left alone.
XCODE ?= /Applications/Xcode.app/Contents/Developer
# Compiling MLX's C++ at full width can push an 8 GB machine into swap.
JOBS  ?= 4

ROOT    := $(CURDIR)
DERIVED := $(ROOT)/build
# MTL_FAST_MATH=NO matches MLX's own shader build (-fno-fast-math). Xcode's
# default (fast math on) changes RoPE's sin/cos results, and the forward pass
# then drifts from the Python oracle. See docs/decisions/0001-metal-fast-math.md.
XCB     := DEVELOPER_DIR=$(XCODE) xcodebuild -quiet -jobs $(JOBS) \
           -derivedDataPath $(DERIVED) -destination 'platform=macOS,arch=arm64' \
           MTL_FAST_MATH=NO

PY := oracle/.venv/bin/python

.PHONY: build spike generate serve test test-agent test-inference test-backend models fixtures gate gate-workspace trace eval

models:
	grep -v '^#' oracle/models.txt | while read repo rev dir; do \
	  oracle/.venv/bin/hf download $$repo --revision $$rev --local-dir $$dir \
	    --exclude README.md --exclude .gitattributes || exit 1; done

fixtures:
	$(PY) oracle/make_fixtures.py
	$(PY) oracle/make_chat_fixtures.py

build:
	cd Apps/harness && $(XCB) -scheme harness -configuration Release build

HARNESS := $(DERIVED)/Build/Products/Release/harness

spike: build
	$(HARNESS) spike

# make generate PROMPT="Why is the sky blue?"   (add ARGS="--temp 0.7" etc.)
generate: build
	$(HARNESS) generate "$(PROMPT)" $(ARGS)

test: test-agent test-inference test-backend

# Plain SwiftPM (no Metal needed), but with Xcode's toolchain: the Command Line
# Tools' copy of Swift 6.4.2 can't find the Swift Testing macro plug-in here.
test-agent:
	cd Packages/AgentKit && DEVELOPER_DIR=$(XCODE) swift test

test-inference:
	cd Packages/InferenceKit && $(XCB) -scheme InferenceKit -parallel-testing-enabled NO test

test-backend:
	cd Packages/LocalBackend && $(XCB) -scheme LocalBackend -parallel-testing-enabled NO test

# The optional mlx_lm.server backend (dev venv). Stop the harness's own model
# first: only one model should be in memory on 8 GB.
#   make serve MODEL=models/Qwen3-0.6B-4bit PORT=8080
MODEL ?= models/Qwen3-1.7B-4bit
PORT  ?= 8080
# --chat-template replaces the model's template, which we never use (the harness
# renders its own prompt). The point: with no "<tool_call>" in it, mlx-lm 0.32.2
# doesn't load a tool parser, and stops cutting tool calls out of /v1/completions
# output. See docs/decisions/0003-mlx-lm-server.md.
serve:
	$(PY) -m mlx_lm server --model $(MODEL) --port $(PORT) \
	  --chat-template '{% for m in messages %}{{ m.content }}{% endfor %}'

# --- Trying the agent yourself (docs/testing.md) ---
# The M1 gate task, SEEDS runs, graded:   make gate LABEL=baseline SEEDS=10
# Compare a setting:                      make gate LABEL=as-gen SEEDS=10 ARGS="--history as-generated"
LABEL ?= baseline
SEEDS ?= 10
gate: build
	evals/gate/run.sh $(LABEL) $(SEEDS) $(ARGS)

# The gate project in a folder of your choice, to run by hand:   make gate-workspace DIR=/tmp/gate-ws
gate-workspace:
	evals/gate/workspace.sh $(DIR)

# A run's trace, step by step:   make trace TRACE=traces/gate-baseline-s0.jsonl   (ARGS=--raw for full output)
trace:
	@$(PY) evals/trace.py $(TRACE) $(ARGS)

# The eval set (evals/tasks): every task, SEEDS runs each, graded; tune and check splits reported apart.
#   make eval LABEL=baseline SEEDS=3                 make eval LABEL=x SPLIT=tune ARGS="--temp 0"
SPLIT ?= all
MODE ?= all
EVAL_SEEDS ?= 1
eval: build
	$(PY) evals/run.py --label $(LABEL) --seeds $(EVAL_SEEDS) --split $(SPLIT) --mode $(MODE) -- $(ARGS)
