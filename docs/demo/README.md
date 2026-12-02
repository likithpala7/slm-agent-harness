# Recording the demo GIF

The demo runs the real model on a small sample project. It shows a question answered with tools, an edit with its
diff and approval, and a workflow. It takes about 40 seconds.

## With VHS (scripted, repeatable)
```
brew install vhs                      # also installs ttyd and ffmpeg
make build
scripts/demo-workspace.sh             # creates /tmp/harness-demo
vhs docs/demo/demo.tape               # writes docs/demo/demo.gif
```
Then uncomment the `![demo]` line near the top of the main README. Run `scripts/demo-workspace.sh` again before each
take: the demo fixes the typo and writes TODO.md, so a second take has nothing to do.

The model samples (temperature 0.7), so takes differ. Some take an extra step, for example a `list_dir` on a file
followed by the hint "use read_file". That still makes a fine demo, because recovering from mistakes is what the
harness is for. Keep the take you like.

## By hand
Open a terminal at about 110×32 characters, start a screen recording (Cmd-Shift-5), and type:
```
scripts/demo-workspace.sh
H=./build/Build/Products/Release/harness
$H chat --workspace /tmp/harness-demo
  Give me a three-bullet summary of design.md.
  Fix the typo 'teh' in README.md (it should be 'the'), without changing anything else.     (answer y)
  /quit
$H workflow todo-report --workspace /tmp/harness-demo                                        (answer y)
cat /tmp/harness-demo/TODO.md
```
Convert the recording with `ffmpeg -i demo.mov -vf "fps=12,scale=1100:-1" docs/demo/demo.gif`, or with gifski for a
smaller file. Keep the GIF under about 8 MB so GitHub shows it inline.
