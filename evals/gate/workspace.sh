#!/bin/zsh
# Creates the M1 gate project in a fresh folder: 3 TODO comments in 2 Swift files,
# plus two files with no TODOs. Deletes the folder first if it exists.
#   evals/gate/workspace.sh /tmp/gate-ws
set -eu
W=${1:?usage: workspace.sh <folder>}
rm -rf $W && mkdir -p $W/src $W/docs
printf 'import Foundation\n\n// TODO: read the port from the config file instead of hard-coding it\nlet port = 8080\n\nfunc start() {\n    // TODO: handle the error when the port is already in use\n    print("listening on \\(port)")\n}\n' > $W/src/app.swift
printf 'func clamp(_ x: Int, _ lo: Int, _ hi: Int) -> Int {\n    // TODO: assert that lo <= hi\n    return min(max(x, lo), hi)\n}\n' > $W/src/util.swift
printf '# Tiny server\nA small example project.\n' > $W/README.md
printf 'Remember: the docs folder is empty for now.\n' > $W/docs/notes.txt
