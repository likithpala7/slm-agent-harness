# 01 — Loading: what a model is on disk

A model directory (`models/Qwen3-0.6B-4bit/`) holds three things: a **config** (shapes), **weights**
(numbers), and a **tokenizer** (text ↔ integers). Unit 1 loads and checks all three. No math yet.

## Config → `Load/ModelConfig.swift`
`config.json` sets every shape. For the two models:

| | 0.6B | 1.7B | Used for |
|---|---|---|---|
| `hidden_size` | 1024 | 2048 | Width of each token's vector between layers |
| `num_hidden_layers` | 28 | 28 | Transformer blocks |
| `num_attention_heads` | 16 | 16 | Query heads |
| `num_key_value_heads` | 8 | 8 | K/V heads (each shared by 2 query heads: **GQA**) |
| `head_dim` | 128 | 128 | Width of one head |
| `intermediate_size` | 3072 | 6144 | MLP inner width |
| `tie_word_embeddings` | true | true | The output layer reuses the embedding matrix |

`validate()` rejects configs we'd get silently wrong, such as an untied output head, rather than loading them.

`kvBytesPerToken` turns the config into memory: 28 layers × (K and V) × 8 heads × 128 × 2 bytes =
**114,688 bytes per token** for the 1.7B, so 8K tokens is 0.94 GB. The test checks this number, which came
from the plan.

## Weights → `Load/Weights.swift`
All weight matrices except the norms are **4-bit affine quantized**. A logical `[out, in]` matrix is stored as:
- `weight`: `[out, in/8]` uint32. Eight 4-bit integers are packed into each 32-bit word.
- `scales`, `biases`: `[out, in/64]` bf16. Each group of 64 consecutive input values shares one scale and one bias.
- Real value = `scale × q + bias`, with `q` in 0…15.

That's why the 0.6B's embedding is `[151936, 128]`: 1024 inputs ÷ 8 per word = 128.
Per 64 values: 64 × 4 bits + 2 × 16 bits = 288 bits, which is **4.5 bits per weight**, not 4.

The loader removes each tensor from a dictionary as it checks the shape. Anything left over is a tensor
we didn't expect, so `extraTensorIsRejected` passes a config with one layer too few and expects an error.

**MLX loads lazily.** `loadArrays` reads the headers and maps the file. Bytes enter memory when first used,
which is why loading is fast and the memory cost only shows up in M0b's forward pass.

## Tokenizer → `Load/TextTokenizer.swift`
Byte-level BPE from `tokenizer.json`, via swift-transformers. Two behaviours matter:
1. **No automatic special tokens.** Qwen3 has no BOS token, and M1's chat renderer writes `<|im_start|>` itself.
2. **Special tokens are single IDs.** `<|im_end|>` must encode to 151645, not to 7 pieces of punctuation.
   The test re-encodes whole chat prompts and requires identical IDs.

From the fixtures: `"Numbers 1234567"` → `… 220, 16, 17, 18, 19, 20, 21, 22`. Qwen splits digits one per token
(220 is the space). Small models do arithmetic one digit token at a time.

## Golden fixtures → `oracle/make_fixtures.py`
The Python oracle (pinned mlx-lm) writes what correct looks like for 5 prompts per model:
tokenizer IDs, top-20 logits from a single forward pass, and 64 greedy tokens with the **top-2 margin** at each step.

A margin near zero is a near-tie, where tiny rounding differences can legitimately pick another token. The 1.7B
`code` prompt has a margin of exactly 0.000 at step 42: a perfect tie in bf16. Unit 4's test must allow for that
rather than demand bit-exact output after it.

## Run it
```
make models     # 1.3 GB, pinned revisions from oracle/models.txt
make fixtures   # regenerates the JSON (only after changing the oracle)
make test-inference
```

## Exercises
1. Compute the packed `weight` shape for the 1.7B's `mlp.down_proj` (`in = 6144`, `out = 2048`) before
   reading it from the index file. Then do the same at 3 bits. Why does 3-bit packing get awkward?
2. In `TextTokenizer.encode`, change `addSpecialTokens: false` to `true` and run the tests. Do they fail?
   What does that tell you about Qwen3's tokenizer config?
3. Weights total 335 MB for the 0.6B. Using the table above, roughly how much of that is the embedding
   matrix alone? (It's large because the vocabulary has 151,936 entries.)
