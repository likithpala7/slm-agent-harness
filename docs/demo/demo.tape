# Records docs/demo/demo.gif with VHS (https://github.com/charmbracelet/vhs):
#   scripts/demo-workspace.sh && vhs docs/demo/demo.tape
# Runs the real model, so replies differ a little from run to run.
#
# Waits match the cursor line (VHS's default). `Wait+Screen` reads the top rows
# of the buffer, which stop changing once the chat scrolls.
Output docs/demo/demo.gif
Set Shell zsh
Set FontSize 15
Set Width 1300
Set Height 780
Set Padding 16
Set TypingSpeed 35ms
Set Theme "Catppuccin Mocha"

Hide
Type "export PATH=$PWD/build/Build/Products/Release:$PATH PROMPT='$ ' RPROMPT=''; clear" Enter
Sleep 500ms
Show

# 1. Questions about the folder: the model reads files with tools.
Type "harness chat --workspace /tmp/harness-demo" Enter
Wait@60s /›\s*$/
Type "Read design.md and summarize it in 3 bullets." Enter
Wait@120s /^›\s*$/
Sleep 2s

# 2. A precise edit: the harness shows the diff and asks first.
Type "Fix the typo 'teh' in README.md (it should be 'the'), without changing anything else." Enter
Wait@120s /approve/
Sleep 1.5s
Type "y" Enter
Wait@120s /^›\s*$/
Sleep 3s
Type "/quit" Enter
Wait@10s /^\$\s*$/
Type "clear" Enter
Sleep 300ms

# 3. A workflow: code does the steps, so it can't wander off.
Type "harness workflow todo-report --workspace /tmp/harness-demo" Enter
Wait@90s /approve/
Sleep 1.5s
Type "y" Enter
Wait@60s /^\$\s*$/
Sleep 1.5s
Type "cat /tmp/harness-demo/TODO.md" Enter
Sleep 4s
