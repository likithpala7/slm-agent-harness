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

.PHONY: build spike generate test test-agent test-inference models fixtures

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

test: test-agent test-inference

# Plain SwiftPM (no Metal needed), but with Xcode's toolchain: the Command Line
# Tools' copy of Swift 6.4.2 can't find the Swift Testing macro plug-in here.
test-agent:
	cd Packages/AgentKit && DEVELOPER_DIR=$(XCODE) swift test

test-inference:
	cd Packages/InferenceKit && $(XCB) -scheme InferenceKit -parallel-testing-enabled NO test
