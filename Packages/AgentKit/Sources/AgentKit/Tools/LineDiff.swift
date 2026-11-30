/// A unified diff between two texts, line by line, for the write_file
/// approval prompt.
///
///     @@ -1,3 +1,3 @@
///      def main():
///     -    print("helo")
///     +    print("hello")
///
/// Longest common subsequence by dynamic programming: O(n·m) time and memory,
/// fine for the files an agent writes. Above `maxCells` it gives up on
/// alignment and shows every old line removed and every new line added.
/// That's still correct, just less readable. (Myers' algorithm would scale;
/// not needed yet.)
enum LineDiff {
    static let maxCells = 4_000_000
    static let context = 2

    enum Op: Equatable { case same(String), removed(String), added(String) }

    static func unified(old: String, new: String, path: String) -> String {
        let a = lines(old)
        let b = lines(new)
        let ops = edits(a, b)
        var out = "--- a/\(path)\n+++ b/\(path)\n"
        for hunk in hunks(ops) { out += hunk }
        return out
    }

    static func lines(_ s: String) -> [String] {
        if s.isEmpty { return [] }
        var parts = s.split(separator: "\n", omittingEmptySubsequences: false).map(String.init)
        if parts.last == "" { parts.removeLast() }  // a final newline ends the last line, it doesn't start one
        return parts
    }

    static func edits(_ a: [String], _ b: [String]) -> [Op] {
        let n = a.count
        let m = b.count
        guard n * m <= maxCells else { return a.map(Op.removed) + b.map(Op.added) }
        // lcs[i][j]: length of the LCS of a[i...] and b[j...]
        var lcs = [[Int32]](repeating: [Int32](repeating: 0, count: m + 1), count: n + 1)
        for i in stride(from: n - 1, through: 0, by: -1) {
            for j in stride(from: m - 1, through: 0, by: -1) {
                lcs[i][j] = a[i] == b[j] ? lcs[i + 1][j + 1] + 1 : max(lcs[i + 1][j], lcs[i][j + 1])
            }
        }
        var ops: [Op] = []
        var i = 0
        var j = 0
        while i < n || j < m {
            if i < n, j < m, a[i] == b[j] {
                ops.append(.same(a[i])); i += 1; j += 1
            } else if j < m, i == n || lcs[i][j + 1] >= lcs[i + 1][j] {
                ops.append(.added(b[j])); j += 1
            } else {
                ops.append(.removed(a[i])); i += 1
            }
        }
        // Show removals before additions within a change, as `diff -u` does.
        var k = 0
        while k < ops.count {
            var end = k
            while end < ops.count, !isSame(ops[end]) { end += 1 }
            if end > k {
                let block = ops[k..<end]
                ops.replaceSubrange(k..<end, with: block.filter { if case .removed = $0 { true } else { false } }
                    + block.filter { if case .added = $0 { true } else { false } })
                k = end
            } else {
                k += 1
            }
        }
        return ops
    }

    static func hunks(_ ops: [Op]) -> [String] {
        let changed = ops.indices.filter { !isSame(ops[$0]) }
        guard !changed.isEmpty else { return [] }
        // Group changes whose context windows touch.
        var groups: [ClosedRange<Int>] = []
        for c in changed {
            let window = max(0, c - context)...min(ops.count - 1, c + context)
            if let last = groups.last, window.lowerBound <= last.upperBound + 1 {
                groups[groups.count - 1] = last.lowerBound...window.upperBound
            } else {
                groups.append(window)
            }
        }
        return groups.map { g in
            // Line numbers where the hunk starts, in the old and new text.
            var oldLine = 1
            var newLine = 1
            for op in ops[..<g.lowerBound] {
                switch op {
                case .same: oldLine += 1; newLine += 1
                case .removed: oldLine += 1
                case .added: newLine += 1
                }
            }
            var body = ""
            var oldCount = 0
            var newCount = 0
            for op in ops[g] {
                switch op {
                case .same(let l): body += " \(l)\n"; oldCount += 1; newCount += 1
                case .removed(let l): body += "-\(l)\n"; oldCount += 1
                case .added(let l): body += "+\(l)\n"; newCount += 1
                }
            }
            // An empty side starts "at" the line before it, as `diff -u` writes it.
            // A count of 1 is left out ("-3" means line 3 only).
            func range(_ start: Int, _ count: Int) -> String {
                count == 0 ? "\(start - 1),0" : count == 1 ? "\(start)" : "\(start),\(count)"
            }
            return "@@ -\(range(oldLine, oldCount)) +\(range(newLine, newCount)) @@\n" + body
        }
    }

    private static func isSame(_ op: Op) -> Bool {
        if case .same = op { true } else { false }
    }
}
