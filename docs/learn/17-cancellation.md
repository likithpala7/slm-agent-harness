# 17 — Cancellation: what Ctrl-C does, at every point of a run

Code: `cancelOnInterrupt` and `TerminalApprover` (`Apps/harness/Sources/harness/Run.swift`), the chat's handler
(`Chat.swift`), `AgentLoop.send` (`settled`, `notRunText`, `ReportingApprover`), `WorkflowRunner.Context.checkCancelled`,
`Generator.generate(stop:)`, `LocalModelBackend.run`, `Subprocess.run`.

## Try it
```
./build/Build/Products/Release/harness chat --workspace .
› Tell me a long story.        then Ctrl-C while it writes
› Create hello.txt with hi.    then Ctrl-C at "approve? [y/N]"
```
`harness run` and `harness workflow`: the first Ctrl-C stops the run (exit code 130), a second quits at once. In chat,
Ctrl-C stops the reply in progress; at the `›` prompt it quits.

## One mechanism: Swift task cancellation
The CLI ignores SIGINT as a signal (`SIG_IGN`) and watches for it with a dispatch source. The handler calls `cancel()` on
the Task running the loop. Everything below checks `Task.isCancelled`, or is woken by the cancellation:

| Where the run is | What notices | What happens |
|---|---|---|
| Prefill (long prompt) | `Generator` checks a `StopFlag` between 2,048-token chunks | Stops before the first token; the cache keeps the finished chunks |
| Decoding | `onText` returns false at the next token | Generation ends; the cut-off reply is not added to the conversation |
| `mlx_lm.server` | The HTTP stream is cancelled, closing the socket | The server stops generating |
| Approval prompt | `withTaskCancellationHandler` sets a flag; the terminal read gives up within 100 ms | Denied, recorded as "denied (stopped)" |
| Shell command | `Subprocess` polls `Task.isCancelled` every 20 ms | SIGTERM to the whole process group, SIGKILL after 2 s if anything is left |
| Between steps or calls | `AgentLoop` checks before each step and each call | No further model turns or tool calls |
| Workflow | `checkCancelled()` before every model question and before the write | Nothing is written |

## Keeping the conversation well formed
The loop keeps `settled`: the conversation as of the last complete step. On cancellation it returns that, not the
work in progress:
- **Nothing ran yet** (stopped during the first reply): the conversation is exactly what it was before. Your message
  is dropped, as if never sent.
- **Tools ran:** their results stay, because they happened (a write is on disk). Calls in the same turn that didn't run
  get the result `Not run: the user stopped the run before this call ran.`, so every call has a result. A call stopped
  at its approval prompt gets that result too, not "The user denied this action": you didn't reject it, and the model
  shouldn't learn that you did.
- **A cut-off reply** is dropped: nothing in it ran, and half a tool call in history would only invite copying.

The local backend's cache follows the same rule: it holds the first `cache.offset` tokens of prompt + reply,
wherever the stop came, so the next request reuses exactly what is valid.

## Two bugs this work found
1. **`poll()` doesn't work on terminals on macOS.** It reports `/dev/tty` as ready (`POLLNVAL`), and the `read`
   that follows blocks. The first version of the cancellable approval prompt hung for exactly this reason.
   `select()` works.
2. **Every shell command started with SIGTERM blocked.** A child inherits the spawning thread's signal mask, and
   libdispatch's worker threads, where Swift concurrency runs, block most signals. So SIGTERM never reached commands,
   and every timeout or stop waited the full 2 s grace period for SIGKILL. A command's own `trap` still ran (bash
   unblocks a signal when you trap it), which hid the bug, but its children kept running. The fix:
   `POSIX_SPAWN_SETSIGMASK` with an empty mask. Stopping a command now takes milliseconds
   (`commandsGetSIGTERMAndCanCleanUp`).

Both were found by driving the real CLI in a pseudo-terminal and timing it, not by unit tests: the 2 s was there in
the old test timings (a 1 s timeout test took 3.0 s), but no test checked for it.

## Limits
- Prefill stops between chunks, so a stop can take one chunk's time (2,048 tokens: about a second or two on the 1.7B).
- Decide-then-force scoring (a few forward passes) is not interruptible. It is short.
- A process that leaves the group (`setsid`) can outlive a stop; M3's sandbox is the real fence.

## Exercises
1. Remove the `settled` logic (return `transcript` on cancel), stop a chat reply during the first step, then send
   another message. Run `/prompt`: what does the model see, and why might it reply to the wrong message?
2. Why does the approval read open `/dev/tty` itself instead of using stdin? What would go wrong in `harness chat` if
   a stopped approval left its reading thread behind?
3. Write `trap 'echo bye' TERM; sleep 30` as a `run_shell` command and stop it. Before the signal-mask fix, which
   process would print "bye" and which would linger? Check your answer against `commandsGetSIGTERMAndCanCleanUp`.
