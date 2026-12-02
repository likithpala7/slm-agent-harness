#!/bin/sh
# Creates a small sample project for the demo (docs/demo/README.md).
# usage: scripts/demo-workspace.sh [folder]   (default: /tmp/harness-demo)
set -eu
dir="${1:-/tmp/harness-demo}"
rm -rf "$dir"
mkdir -p "$dir/src"
cat > "$dir/README.md" <<'MD'
# Price service

The quick brown fox jumps over teh lazy dog.
Serves current prices to the storefront.
MD
cat > "$dir/design.md" <<'MD'
# Cache design

The service keeps recent query results in an in-memory LRU cache.

## Size
The cache holds at most 10,000 entries. When it is full, the least recently used entry is evicted.

## Expiry
Every entry expires after 15 minutes, even if it is used often, so stale prices never live long.

## Invalidation
When a price changes, the writer publishes an event and every server drops the matching entry.
MD
cat > "$dir/src/server.js" <<'JS'
// TODO: read the port from the environment
const port = 8080;
function start() { console.log(`listening on ${port}`); }
module.exports = { start };
JS
cat > "$dir/src/cache.js" <<'JS'
// FIXME: entries never expire when the clock goes backwards
const entries = new Map();
module.exports = { entries };
JS
echo "$dir"
