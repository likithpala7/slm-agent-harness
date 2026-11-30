"""Dump golden fixtures from the pinned mlx-lm reference, for the Swift tests.

Run with `make fixtures`. Output: Packages/InferenceKit/Tests/InferenceKitTests/Fixtures/<model>.json

Everything here is reference behaviour; nothing in this file ships in the harness.
"""

import importlib.metadata as md
import json
from pathlib import Path

import mlx.core as mx
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.sample_utils import apply_top_k, apply_top_p, make_logits_processors, make_sampler

# Seeded sampling. The harness owns its randomness (one key per request, split
# once per step) instead of mlx-lm's global RNG, so the oracle does the same.
SAMPLE = {"temp": 0.7, "top_p": 0.9, "seed": 7, "tokens": 32, "prompts": ["short", "code"]}
# Qwen3's recommended non-thinking settings (model card), plus the presence
# penalty it suggests against repetition: top-p then top-k (mlx-lm's order),
# and the penalty applied to logits over the last 20 tokens of the context.
SAMPLE_QWEN = {"temp": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5, "seed": 7, "tokens": 32,
               "prompts": ["short", "code", "tools"]}
CHUNKED = {"prefill_step_size": 256, "prompts": ["long"]}


def keyed_sampler(temp: float, top_p: float, seed: int, top_k: int = 0):
    key = mx.random.key(seed)

    def sample(logprobs):
        nonlocal key
        key, sub = mx.random.split(key)
        if 0 < top_p < 1:
            logprobs = apply_top_p(logprobs, top_p)
        if top_k > 0:
            logprobs = apply_top_k(logprobs, top_k)
        return mx.random.categorical(logprobs * (1.0 / temp), key=sub)

    return sample


def run(model, prompt, sampler, n, eos, **kw):
    """generate_step, collecting tokens and top-2 margins until n tokens or eos."""
    tokens, margins = [], []
    for (token, logprobs), _ in zip(generate_step(prompt, model, sampler=sampler, **kw), range(n)):
        token = int(token)
        top2 = mx.sort(logprobs.astype(mx.float32))[-2:].tolist()
        tokens.append(token)
        margins.append(top2[1] - top2[0])  # small margin = near-tie, may flip
        if token in eos:
            break
    return tokens, margins

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Packages/InferenceKit/Tests/InferenceKitTests/Fixtures"
TOP_K = 20
GREEDY_TOKENS = 64

# Encoding edge cases: spaces, unicode, emoji, digits, code, special tokens.
TOKENIZER_TEXTS = [
    "Hello, world!",
    "  leading spaces and trailing  ",
    "café naïve résumé",
    "日本語のテキスト",
    "emoji 🤖🚀 and a flag 🇯🇵",
    "Numbers 1234567 and 3.14159",
    'def f(x):\n\treturn {"a": [1, 2]}\n',
    "<|im_start|>user\nhi<|im_end|>",
    '<tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n</tool_call>',
]

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative path"}},
                "required": ["path"],
            },
        },
    }
]

LONG_TEXT = " ".join(
    f"Line {i}: the quick brown fox jumps over the lazy dog." for i in range(60)
)

# name, messages, tools. Chosen so prompt lengths cross 256/512-token cache steps.
PROMPTS = [
    ("short", [{"role": "user", "content": "What is the capital of France?"}], None),
    ("system", [
        {"role": "system", "content": "You are terse. Answer in one sentence."},
        {"role": "user", "content": "Explain what a KV cache is."},
    ], None),
    ("code", [{"role": "user", "content": "Write a Python function that reverses a string."}], None),
    ("tools", [{"role": "user", "content": "Show me the contents of notes.txt"}], TOOLS),
    ("long", [{"role": "user", "content": LONG_TEXT + "\n\nHow many lines were there?"}], None),
]


def top_k(row: mx.array, k: int):
    row = row.astype(mx.float32)
    idx = mx.argsort(-row)[:k]
    return {"ids": idx.tolist(), "values": row[idx].tolist()}


def fixture_for(repo: str, rev: str, local_dir: str) -> dict:
    model, tok = load(str(ROOT / local_dir))
    out = {
        "meta": {
            "repo": repo,
            "revision": rev,
            "mlx": md.version("mlx"),
            "mlx_lm": md.version("mlx-lm"),
            "logits_dtype": None,
        },
        "tokenizer": [],
        "prompts": [],
    }

    for text in TOKENIZER_TEXTS:
        ids = tok.encode(text, add_special_tokens=False)
        assert tok.decode(ids) == text, f"round trip failed: {text!r}"
        out["tokenizer"].append({"text": text, "ids": ids})

    for name, messages, tools in PROMPTS:
        ids = tok.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, enable_thinking=False
        )
        prompt = mx.array(ids)

        # 1. One forward pass over the whole prompt, no cache: tests the model alone.
        logits = model(prompt[None])[0]
        out["meta"]["logits_dtype"] = str(logits.dtype)
        last = logits[-1]
        forward = {
            "first_position": top_k(logits[0], TOP_K),
            "last_position": top_k(last, TOP_K),
            # Whole-vector summaries catch errors outside the top-k.
            "last_mean": last.astype(mx.float32).mean().item(),
            "last_std": mx.sqrt(mx.var(last.astype(mx.float32))).item(),
        }

        # 2. The cache path: prefill all but the last token, then run the last
        #    token alone against the cache, as generate_step's first step does.
        cache = make_prompt_cache(model)
        model(prompt[None, :-1], cache=cache)
        step = model(prompt[None, -1:], cache=cache)[0, -1]
        forward["cached_last"] = top_k(step, TOP_K)
        forward["cached_last_mean"] = step.astype(mx.float32).mean().item()

        # 3. mlx-lm's own greedy generation: tests the cache + generate loop.
        eos = tok.eos_token_ids
        tokens, margins = run(model, prompt, make_sampler(temp=0.0), GREEDY_TOKENS, eos)
        entry = {
            "name": name,
            "ids": ids,
            "forward": forward,
            "greedy": {"tokens": tokens, "top2_margins": margins, "text": tok.decode(tokens)},
        }

        # 4. Prompt prefilled in several chunks instead of one.
        if name in CHUNKED["prompts"]:
            step = CHUNKED["prefill_step_size"]
            t, _ = run(model, prompt, make_sampler(temp=0.0), GREEDY_TOKENS, eos,
                       prefill_step_size=step)
            entry["greedy_chunked"] = {"prefill_step_size": step, "tokens": t}

        # 5. Seeded temperature + top-p sampling.
        if name in SAMPLE["prompts"]:
            s = SAMPLE
            t, _ = run(model, prompt, keyed_sampler(s["temp"], s["top_p"], s["seed"]),
                       s["tokens"], eos)
            entry["sampled"] = {k: s[k] for k in ("temp", "top_p", "seed")} | {"tokens": t}

        # 6. The same with top-k and a presence penalty.
        if name in SAMPLE_QWEN["prompts"]:
            s = SAMPLE_QWEN
            t, _ = run(model, prompt, keyed_sampler(s["temp"], s["top_p"], s["seed"], top_k=s["top_k"]),
                       s["tokens"], eos, logits_processors=make_logits_processors(presence_penalty=s["presence_penalty"]))
            entry["sampled_qwen"] = {k: s[k] for k in ("temp", "top_p", "top_k", "presence_penalty", "seed")} | {"tokens": t}

        out["prompts"].append(entry)
        print(f"  {name}: {len(ids)} prompt tokens, {len(tokens)} generated, "
              f"min margin {min(margins):.3f}")

    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for line in (ROOT / "oracle/models.txt").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        repo, rev, local_dir = line.split()
        print(repo)
        fx = fixture_for(repo, rev, local_dir)
        path = OUT / f"{Path(local_dir).name}.json"
        path.write_text(json.dumps(fx, indent=1, ensure_ascii=False) + "\n")
        print(f"  wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")
        mx.clear_cache()


if __name__ == "__main__":
    main()
