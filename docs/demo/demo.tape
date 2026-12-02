# Records docs/demo/demo.gif with VHS (https://github.com/charmbracelet/vhs):
#   scripts/demo-workspace.sh && vhs docs/demo/demo.tape
# Runs the real model, so replies differ a little from run to run.
Output docs/demo/demo.gif
Set Shell zsh
Set FontSize 15
Set Width 1300
Set Height 780
Set Padding 16
Set TypingSpeed 35ms
Set Theme "Catppuccin Mocha"

Hide
Type "export PATH=$PWD/build/Build/Products/Release:$PATH; clear" Enter
Show

# 1. Questions about the folder: the model reads files with tools.
Type "harness chat --workspace /tmp/harness-demo" Enter
Wait+Screen@60s /type a message/
Type "Give me a three-bullet summary of design.md." Enter
Wait+Screen@90s /tokens out/
Sleep 2s

# 2. A precise edit: the harness shows the diff and asks first.
Type "Fix the typo 'teh' in README.md (it should be 'the'), without changing anything else." Enter
Wait+Screen@90s /approve\?/
Sleep 1.5s
Type "y" Enter
Wait+Screen@90s /Wrote README/
Sleep 5s
Type "/quit" Enter
Sleep 1s

# 3. A workflow: code does the steps, so it can't wander off.
Type "harness workflow todo-report --workspace /tmp/harness-demo" Enter
Wait+Screen@90s /approve\?/
Sleep 1.5s
Type "y" Enter
Wait+Screen@60s /Wrote TODO.md/
Type "cat /tmp/harness-demo/TODO.md" Enter
Sleep 4s
