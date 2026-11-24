# Xcode is selected per command, so the global `xcode-select` is left alone.
XCODE ?= /Applications/Xcode.app/Contents/Developer
# Compiling MLX's C++ at full width can push an 8 GB machine into swap.
JOBS  ?= 4

ROOT    := $(CURDIR)
DERIVED := $(ROOT)/build
XCB     := DEVELOPER_DIR=$(XCODE) xcodebuild -quiet -jobs $(JOBS) \
           -derivedDataPath $(DERIVED) -destination 'platform=macOS,arch=arm64'

.PHONY: build spike test test-agent test-inference

build:
	cd Apps/harness && $(XCB) -scheme harness -configuration Release build

spike: build
	$(DERIVED)/Build/Products/Release/harness

test: test-agent test-inference

test-agent:
	cd Packages/AgentKit && swift test

test-inference:
	cd Packages/InferenceKit && $(XCB) -scheme InferenceKit test
