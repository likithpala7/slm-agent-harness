# Project Brief: Mac-Native Agent Harness

> Handoff brief for Claude Code. Please read the whole thing, then **propose a concrete plan (repo layout, milestones, first tasks) and confirm it with me before writing code.** Verify any library API names mentioned here against current docs; some are from memory and may have changed.

## Goal
Build my own **agent harness** that runs natively on macOS (Apple Silicon): the runtime that sits between a model and its tools — agent loop, tool execution, context management, model backends, and a fast local inference path.

**Scope: the harness only.** Not a consumer assistant: no notification summarization, no assistant UX. The harness should be general enough that an assistant *could* be built on it later, but that is out of scope.

This is a **learning project first**. I want to start low level and understand every layer, then optimize inference performance myself. No agent frameworks (no LangChain etc.). I write the agent loop.

## Hardware & environment
- **Primary dev machine: MacBook Air M2, 8 GB unified memory.** Everything must work within this. (~100 GB/s memory bandwidth; decode is bandwidth-bound.)
- macOS version: **TBD — check first** (`sw_vers`). macOS 26+ unlocks Apple's on-device Foundation Models framework and the Containerization framework (useful for a sandbox).
- Optional remote model backend: my Windows PC (RTX 4070 Super, 12 GB VRAM) running vLLM/Ollama in WSL2, reachable over LAN/Tailscale via an OpenAI-compatible endpoint.

## Architecture (target)
1. **Model backends (pluggable, one OpenAI-compatible interface):**
   - Local MLX: small models (Qwen3 1.7B/4B at 4-bit) via my own generate loop, later my own server
   - Apple Foundation Models (if macOS 26+)
   - Remote: the 4070 PC, and a cloud API
   - Optional router that picks a backend per request
2. **Agent loop:** messages + tool schemas → model → execute tool calls → append results → repeat until done. Includes:
   - retry/repair for malformed tool-call JSON (small models break often)
   - append-only context so prefix caching works
   - context-budget management (truncation/summarization when near the limit)
   - step limits, cancellation, structured logging/tracing of every step
3. **Tool system:** typed tool registry with JSON schemas; built-ins (`list_dir`, `read_file`, `write_file`, `run_shell`); confirm-before-execute policy for destructive/shell actions. Later: MCP client (consume external tools) and MCP server (expose my tools).
4. **Sandbox (later):** run shell/code tools in isolation, e.g. `sandbox-exec` (Seatbelt) first, Apple Containerization Linux VM if on macOS 26+.
5. **Interfaces:** CLI first. Optionally a local HTTP API (separate "model API" where the client executes tools vs. "agent API" where the server runs the loop). A UI is not a priority.

## Milestones
- **M0 — Tokens from a local model:** install `mlx-lm`, load a small 4-bit model, write my own generation loop by hand (tokenize → forward → sample with temperature/top-p → append), with my own KV cache handling.
- **M1 — Raw agent loop:** plain HTTP + JSON against `mlx_lm.server` (or my M0 code wrapped as a server). Tool registry, 3–4 tools, confirm-before-shell, malformed-JSON repair, step tracing. **Key milestone.**
- **M2 — Backends & robustness:** backend abstraction (local MLX / Foundation Models / remote), context-budget management, cancellation, tests with ~20 fixed agent tasks.
- **M3 — Tools & isolation:** MCP client/server, sandboxed shell execution.
- **M4 — Swift:** port the core loop and inference path to Swift (MLX Swift), shipped as a native CLI/daemon.

## Performance track (runs alongside, after M1)
**Build the benchmark harness before any optimization.** Measure: prefill tok/s, decode tok/s, time-to-first-token, peak memory (`mx.get_peak_memory`), and tool-call success rate on the fixed agent task set. Add one optimization at a time and log deltas in a results table.

Optimizations to explore, in rough priority:
1. **Prefix caching:** reuse KV for the static system prompt + tool schemas; save/load prompt cache to disk; then my own longest-common-prefix reuse between turns (trim + prefill only the delta). Biggest win for agents.
2. **Weight quantization:** compare uniform 3-bit vs 4-bit vs mixed (keep embeddings/lm_head and first/last layers higher precision). Plot perplexity + tool-call success vs tok/s.
3. **KV cache:** KV quantization and rotating/capped cache; measure memory saved vs dequant overhead at 4–8K context.
4. **Attention / kernels:** baseline `mx.fast.scaled_dot_product_attention`; then custom Metal kernels via `mx.fast.metal_kernel` (e.g., fused dequant-matmul, decode attention). CUDA concepts map over (threadgroups≈blocks, SIMD groups≈warps).
5. **Decoding acceleration:** prompt-lookup (n-gram) decoding first (no draft model); constrained JSON decoding + jump-forward for tool calls. Draft-model speculative decoding is lower priority: small quantized models on Apple Silicon are already fast enough that draft overhead often doesn't pay off, and 8 GB makes two models tight.
6. **Graph-level:** `mx.compile` the step function, one `mx.eval` per step, `mx.set_wired_limit`.

Profiling: Instruments (Metal System Trace) for kernel work.

## Constraints / preferences
- Low level over convenience; I want to understand each layer.
- One model resident at a time on 8 GB; keep context ~4–8K during testing.
- Destructive or shell actions require explicit confirmation.
- One repo.

## References to study
- **Osaurus** (github.com/osaurus-ai/osaurus): Swift-native Mac harness. Patterns worth borrowing: separate model API vs agent API; RAG-based tool selection instead of stuffing all tools in context; memory distilled at session end; single-residency handoff between local models; Containerization-based sandbox with Seatbelt fallback.
- **Agent!** (macOS26/Agent): native integration via XPC, SMAppService, Apple Events.
- Apple WWDC26 session 232, "Run local agentic AI on the Mac using MLX".
- mlx-lm source (`generate.py` for prompt cache + speculative decoding cache trimming).

## Open questions for the plan
- macOS version on the Air (decides Foundation Models + Containerization availability)
- Python-first then Swift, or Swift from the start for the loop?
- When to bring in the 4070 PC backend
