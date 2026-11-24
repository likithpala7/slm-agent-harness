import Testing

@testable import InferenceKit

@Test func matmulRunsOnGPU() {
    #expect(ToolchainSpike.matmul() == [19, 22, 43, 50])
}

@Test func customMetalKernelRuns() {
    #expect(ToolchainSpike.customKernel() == [1, 4, 9, 16])
}
