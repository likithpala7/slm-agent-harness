/// A single-turn Qwen3 chat prompt, written out by hand.
///
/// Stopgap for M0b so `harness generate` can talk to the model. M1 replaces it
/// with the full append-only renderer (multi-turn, tools). The test checks this
/// produces exactly the IDs the official chat template gives the oracle.
public enum ChatPrompt {
    /// `thinking: false` pre-fills an empty <think> block, which is how the
    /// template's `enable_thinking=False` switches reasoning off.
    public static func qwen3(user: String, system: String? = nil, thinking: Bool = false) -> String {
        var s = ""
        if let system { s += "<|im_start|>system\n\(system)<|im_end|>\n" }
        s += "<|im_start|>user\n\(user)<|im_end|>\n<|im_start|>assistant\n"
        if !thinking { s += "<think>\n\n</think>\n\n" }
        return s
    }
}
