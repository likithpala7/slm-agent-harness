# 15 — Workflows: code owns the steps, the model answers small questions

Code: `Packages/AgentKit/Sources/AgentKit/Workflows/Workflows.swift`, `Apps/harness/Sources/harness/Workflow.swift`.
Tests: `WorkflowTests.swift`. Results: `experiments/2026-12-03-workflows/`. Scope: decision 0005.

## Try it
```
make build
./build/Build/Products/Release/harness workflow todo-report --workspace /path/to/project
./build/Build/Products/Release/harness workflow docs-index  --workspace . --folder docs/learn
./build/Build/Products/Release/harness workflow changelog   --workspace /path/to/a/git/repo
```
Each prints its steps (`· 11 markdown files in docs/learn`, then one line per file), asks before writing (with the
diff), and writes a trace like every other command.

## The shape
```swift
todo-report:  code finds TODO/FIXME lines            → code writes TODO.md         (no model)
docs-index:   code lists *.md  → model: 1 sentence per file, fresh prompt each → code writes INDEX.md
changelog:    code runs git log → model: Added|Fixed|Changed per commit, fresh prompt each → code writes CHANGELOG.md
```
- `Context.ask(system:user:maxTokens:)` is the only way a workflow talks to the model: a brand-new `Transcript` with
  no tools and one user message, every time. Nothing from earlier calls is visible, so there's nothing to copy.
- `Context.write` goes through `ToolRegistry.execute` with a `write_file` call: the same diff, approval and re-check as a
  model's write. A denied write is a failed workflow, never a success.
- The changelog's `git log` is a fixed, read-only command chosen by code, not by the model, so it doesn't ask.
- Replies are cleaned up defensively (`firstSentence` drops bullets, quotes and "Sentence:" labels; `section` falls
  back to keywords if the reply isn't one of the three words).

## The result
6 tasks, 18 runs: open loop 3/18, workflows 18/18, including the 9 runs of check tasks written blind. That's the
paper's finding (arXiv 2607.08938) at its sharpest: a small model is reliable when the job is narrow, and the harness
can make it narrow.

## When to write a workflow
When a job is multi-step and repeatable: the open loop would have to plan and keep track, but the steps are the same
every time. Keep the model's part to questions with short answers you can check or clean up.

## Exercises
1. `todo-report` uses no model at all. Name a version of the job where the model *would* add something (hint: grouping
   or prioritizing), and say what could go wrong.
2. In `changelog`, the model's one-word answer is parsed by `section(from:subject:)`. Give a reply that would be
   misfiled, and change the parsing so it isn't.
3. Write a fourth workflow: `readme-summary` (one paragraph describing a project from its top-level files). Which
   parts are code, which are model questions, and how would you add an eval task for it?
