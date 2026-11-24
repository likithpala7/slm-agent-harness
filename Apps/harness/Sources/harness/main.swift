import Foundation
import InferenceKit

// M0a spike. Replaced by real subcommands in M0b.
let matmul = ToolchainSpike.matmul()
let squared = ToolchainSpike.customKernel()
print("matmul        \(matmul)  expected [19, 22, 43, 50]")
print("metalKernel   \(squared)  expected [1, 4, 9, 16]")
print("peak memory   \(ToolchainSpike.peakMemoryBytes) bytes")

let ok = matmul == [19, 22, 43, 50] && squared == [1, 4, 9, 16]
print(ok ? "toolchain OK" : "toolchain FAILED")
exit(ok ? 0 : 1)
