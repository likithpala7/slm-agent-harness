# 08 — Tools, the workspace fence, and asking first

Code: `Packages/AgentKit/Sources/AgentKit/Tools/`. Tests: `ToolTests.swift` (`make test-agent`), using real
temporary folders, symlinks and processes.

## The shape: prepare, then (maybe) ask, then perform
```
CallAttempt ──► ToolRegistry.execute
                  │ invalid call?        → its feedback text goes back to the model (unit 07)
                  │ tool.prepare(args)   → checks paths and arguments; nothing happens yet
                  │ needs approval?      → Approver.approve(request)   no → "The user denied this action"
                  └ action.perform()     → the actual read / write / command
```
A tool can't act on its own. `prepare` returns a `PreparedAction`: an optional `ApprovalRequest` plus a closure
that does the work. Only the registry calls that closure, and only after asking when a request is attached.
**The policy lives in one function**, so a new tool can't forget to ask.

| Tool | Asks? | The user sees |
|---|---|---|
| `read_file` | no | — |
| `list_dir` | no | — |
| `write_file` | always | the diff, or the whole new file |
| `run_shell` | always | the exact command and its timeout |

If the call was repaired (unit 07), the request carries the repairs, so the user knows they're approving the
*repaired* version. `DenyAll` is the default approver: with no terminal to ask, nothing risky runs.

## The workspace fence (`Workspace.swift`)
Every path goes through `resolve`, which allows it only if, **after following every symlink**, it lands in the
workspace root or inside it:
```
src/main.swift          ok
../secrets              outside
/etc/passwd             outside
link-to-etc/hosts       a symlink inside, pointing outside: refused
~/.ssh/id_ed25519       "~" refused outright (it's a shell feature, not a path)
```
Details that matter:
- **`realpath(3)`, not Foundation.** `URL.resolvingSymlinksInPath()` strips a leading `/private`, so
  `/private/tmp/w` and `/tmp/w` would compare as different folders.
- **Files that don't exist yet** (for `write_file`): resolve the deepest folder that exists and check it. The
  missing rest may not contain `..`.
- **Broken symlinks.** A link to a missing file outside the workspace makes `realpath` fail, so the path looks like
  "not created yet". Writing through it would follow the link outside, so it's refused. The test
  `followsSymlinksBeforeDeciding` fails if you delete that check (try it).
- **Known gap, documented:** between the check and the use, something could swap a folder for a symlink. Only the
  agent's own approved commands could do that here. M3's sandbox closes it at the OS level.

## write_file: what you approve is what happens
- The approval shows a unified diff (`LineDiff.swift`, longest common subsequence), tested against `/usr/bin/diff -U2`.
- Approval can take minutes. Before writing, `perform` checks that **the path still resolves the same way** and
  **the file still has the contents the diff was made from**. If not, nothing is written and the model is told to
  read the file again. Otherwise you'd have approved one change and gotten another.
- Writing the same content is a no-op and doesn't ask.
- The write is atomic (temporary file, then rename), and missing parent folders are created.

## run_shell: posix_spawn, not Process (`Subprocess.swift`)
`/bin/zsh -f -c <command>` in the workspace root. `Process` can't do three things we need:
1. **Own process group** (`POSIX_SPAWN_SETPGROUP`). `make test` starts compilers that start more processes. On
   timeout we send SIGTERM to the whole group (`kill(-pgid, …)`), then SIGKILL after 2 s, so nothing keeps running.
   Background jobs left behind when the command ends are stopped the same way.
2. **No inherited file descriptors** (`POSIX_SPAWN_CLOEXEC_DEFAULT`). The child gets stdin, stdout, stderr and
   nothing else from the harness: no open model files.
3. **stdin is /dev/null**, so anything waiting for input gets end-of-file immediately. Pagers are turned off too
   (`PAGER=cat`, `TERM=dumb`).

`-f` skips `~/.zshrc`: no aliases or plugins changing what a command does. PATH still comes from the harness's
environment.

Output is read on a separate thread with `poll`, keeping the **first and last 4,000 bytes**. Errors are usually at
the end, context at the start. A process that escaped the group and keeps the pipe open can't hang the read:
once the command has ended, the reader stops after 100 ms without data.

Change `kill(-pgid, …)` to `kill(pgid, …)` and two tests fail: the background `sleep` survives.

## Limits (`ToolLimits`)
About 8,000 characters per result (~2K tokens), 200 directory entries, and a 60 s default timeout (the model can
ask for up to 600). With a 4–8K token context, one `cat` of a big file must not crowd out everything else.
M2's context budget builds on this.

## Exercises
1. Make `ReadFile.prepare` return an `ApprovalRequest`. Which tests fail, and why is that the right outcome?
   Then think: is there a file inside the workspace where *reading* should ask? (Hint: `.env`.)
2. Run `harness`-style: in a scratch folder, `ln -s /etc etc` and try `read_file etc/hosts` through a test. Then
   remove the `checkInside` call in `resolve` and watch the same test pass the path through.
3. `timeoutStopsTheWholeProcessGroup` starts `sleep 30 &`. Rewrite the command so the child escapes the group with
   `setsid` (or `perl -e 'setpgrp; sleep 30'`). Does the tool still return within the timeout? Is the child
   stopped? What would stop it?
