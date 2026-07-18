# Standalone Qwen3

From-scratch, dependency-light PyTorch implementations of Alibaba's **Qwen3** — both the dense and Mixture-of-Experts (MoE) architectures — no 🤗 Transformers required for inference. Four self-contained Jupyter notebooks cover baseline and KV-cached generation for each variant.

## Contents

| Notebook | Description |
|---|---|
| [`standalone-qwen3.ipynb`](./standalone-qwen3.ipynb) | Dense Qwen3 (0.6B–32B): architecture, weight loading, tokenizer, naive text generation. |
| [`standalone-qwen3-plus-kvcache.ipynb`](./standalone-qwen3-plus-kvcache.ipynb) | Dense Qwen3 with a growing key/value cache for faster autoregressive decoding, plus tokens/sec + GPU memory reporting. |
| [`standalone-qwen3-moe.ipynb`](./standalone-qwen3-moe.ipynb) | Qwen3 Mixture-of-Experts (30B‑A3B / 235B‑A22B family): sparse expert routing, weight loading, naive generation. |
| [`standalone-qwen3-moe-plus-kvcache.ipynb`](./standalone-qwen3-moe-plus-kvcache.ipynb) | Qwen3 MoE with the same KV-cache treatment as the dense variant. |

## Features

- **Full architecture from first principles**: grouped-query attention (GQA), RMSNorm, single-base RoPE, optional QK-norm, SwiGLU feed-forward blocks, and embedding weight tying.
- **Sparse Mixture-of-Experts** (`MoEFeedForward`): a linear router selects the top‑*k* experts per token, each token's hidden state is dispatched to its selected experts' SwiGLU MLPs, and outputs are combined with softmax router weights.
- **Loads official pretrained weights** directly from the Hugging Face Hub (`Qwen/Qwen3-*`), including sharded (`*.safetensors.index.json`) checkpoints for the larger dense sizes and all MoE checkpoints.
- **Chat-template-aware tokenizer** (`Qwen3Tokenizer`) supporting base, instruct, and reasoning ("thinking") prompting modes, including `<think>...</think>` tag handling.
- **Streaming, greedy text generation**, with an optional KV cache for faster decoding — the dense KV-cache notebook also reports tokens/sec and peak GPU memory.
- **Tiny dependency footprint**: `torch`, `tokenizers`, `huggingface_hub`, and `safetensors`.

## Model configurations

### Dense Qwen3

One config dict, selected via `CHOOSE_MODEL`:

| Size | emb_dim | Layers | Heads | KV groups | Head dim | Hidden dim |
|---|---|---|---|---|---|---|
| 0.6B | 1024 | 28 | 16 | 8 | 128 | 3072 |
| 1.7B | 2048 | 28 | 16 | 8 | 128 | 6144 |
| 4B | 2560 | 36 | 32 | 8 | 128 | 9728 |
| 8B | 4096 | 36 | 32 | 8 | 128 | 12288 |
| 14B | 5120 | 40 | 40 | 8 | 128 | 17408 |
| 32B | 5120 | 64 | 64 | 8 | 128 | 25600 |

All sizes share: vocab size 151,936, context length 40,960, RoPE base 1,000,000, QK-norm on, `bfloat16`.

A three-way flag (`USE_BASE_MODEL` / `USE_REASONING_MODEL` / `USE_INSTRUCT_MODEL`, exactly one `True`) picks the checkpoint variant and whether the tokenizer wraps prompts in the chat template with thinking enabled.

### Qwen3 MoE

| Param | Value |
|---|---|
| Vocab size | 151,936 |
| Context length | 262,144 |
| Embedding dim | 2048 |
| Layers | 48 |
| Attention heads | 32 |
| KV groups | 4 |
| Head dim | 128 |
| RoPE base | 10,000,000 |
| Experts | 128 |
| Experts per token | 8 |
| Expert hidden dim | 768 |
| dtype | `bfloat16` |

This config is shared across the `A3B`/`A22B`-class checkpoints (the suffix denotes active parameters per token, not total): `Qwen3-30B-A3B`, `Qwen3-30B-A3B-Thinking-2507`, `Qwen3-Coder-30B-A3B-Instruct`, and `Qwen3-235B-A22B-Instruct-2507`. The weight-download cell lists all four `repo_id` options as sequential assignments — as written, only the **last** line takes effect, so comment/uncomment to pick which checkpoint downloads.

## Requirements

- Python 3.10+
- `torch`
- `tokenizers`
- `huggingface_hub`
- `safetensors`

```bash
pip install torch tokenizers huggingface_hub safetensors
```

A CUDA or MPS device is picked up automatically if available; otherwise the model runs on CPU. Qwen3 weights are Apache-2.0 licensed and ungated on the Hub, so no `login()` step is required.

## Usage

1. **Dense notebooks**: set `CHOOSE_MODEL` to the desired size and exactly one of `USE_BASE_MODEL` / `USE_REASONING_MODEL` / `USE_INSTRUCT_MODEL` to `True`, then run top to bottom.
2. **MoE notebooks**: uncomment the single `repo_id` line for the checkpoint you want, then run top to bottom. These checkpoints are large (30B–235B total parameters, sharded across many `safetensors` files) — expect a substantial download and enough VRAM/RAM to hold the weights in `bfloat16`.
3. Each notebook downloads weights and tokenizer from the Hub, builds the model, loads the weights, encodes a prompt with the chat template, and streams generated tokens to stdout.

```python
# excerpt — generation loop (KV-cache notebooks)
for token in generate_text_basic_stream(
    model=model,
    token_ids=input_token_ids_tensor,
    max_new_tokens=500,
    eos_token_id=tokenizer.eos_token_id,
):
    print(tokenizer.decode(token.squeeze(0).tolist()), end='', flush=True)
```

## Notes & limitations

- `MoEFeedForward` routes tokens to experts with a Python loop over unique selected experts per forward pass (not a batched/fused kernel) — not optimized for throughput at 128-expert scale.
- The dense KV cache grows unbounded with generation length (Qwen3 uses uniform full attention, unlike Gemma 3's sliding-window layers), so very long generations will increase memory use accordingly.
- This is an educational/reference implementation meant to make the architecture legible, not a production inference engine.

## Acknowledgements

Architecture and weights follow [Alibaba's Qwen3](https://huggingface.co/collections/Qwen/qwen3) release. This repo reimplements the model independently in plain PyTorch for learning and experimentation purposes.

