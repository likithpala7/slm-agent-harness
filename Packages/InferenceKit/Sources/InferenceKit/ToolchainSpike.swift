import MLX

/// M0a: proves the toolchain works before anything is built on it.
/// The two checks exercise different shader paths:
/// - `matmul` uses MLX's kernels, compiled at build time into a metallib.
/// - `customKernel` is Metal source compiled at run time by the OS.
public enum ToolchainSpike {

    /// [[1,2],[3,4]] x [[5,6],[7,8]], evaluated on the GPU.
    public static func matmul() -> [Float] {
        let a = MLXArray([1, 2, 3, 4] as [Float], [2, 2])
        let b = MLXArray([5, 6, 7, 8] as [Float], [2, 2])
        let c = MLX.matmul(a, b, stream: .gpu)
        eval(c)  // MLX is lazy: nothing runs until here
        return c.asArray(Float.self)
    }

    /// Squares each element with a hand-written kernel body. MLX generates the
    /// function signature from the input and output names.
    public static func customKernel() -> [Float] {
        let kernel = MLXFast.metalKernel(
            name: "spike_square",
            inputNames: ["x"],
            outputNames: ["out"],
            source: """
                uint i = thread_position_in_grid.x;
                out[i] = x[i] * x[i];
                """)
        let x = MLXArray([1, 2, 3, 4] as [Float], [4])
        let out = kernel(
            [x],
            grid: (4, 1, 1),
            threadGroup: (4, 1, 1),
            outputShapes: [[4]],
            outputDTypes: [.float32],
            stream: .gpu)[0]
        eval(out)
        return out.asArray(Float.self)
    }

    public static var peakMemoryBytes: Int { Memory.peakMemory }
}
