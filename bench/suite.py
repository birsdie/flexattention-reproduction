"""What the reproduction measures. AI-generated (Claude); settings taken from the paper.

Paper: "Flex Attention: A Programming Model for Generating Optimized Attention
Kernels" (arXiv 2412.05496, MLSys 2025), Section 6.2: "kv size fixed at 256 MiB,
head dimension at 64, and data type set to bfloat16", 16 query heads with 16 (MHA)
or 2 (GQA) key/value heads.
"""

KV_SIZE_MIB = 256
HEAD_DIM = 64
DTYPE = "bfloat16"
HEADS = [(16, 16), (16, 2)]  # (query heads, key/value heads): MHA and GQA
REPEATS = 3  # each repeat is a fresh process; the tables report the median

# Baseline names are the benchmark script's:
#   math / efficient / cudnn : torch.nn.functional.scaled_dot_product_attention backends
#   fav2                     : FlashAttention-2 from the `flash_attn` package
#   fakv                     : FlashDecoding (`flash_attn_with_kvcache`)
# FlashAttention-3 is left out: the paper used an experimental commit (c1d146c)
# built from source, and no prebuilt package of it exists.
SECTIONS = {
    # Fig. 7 top: causal mask, forward and backward, sequence length 1k to 64k.
    "fig7_top": dict(
        decoding=False,
        mods=["causal"],
        seq_lens=[1024, 4096, 16384, 65536],
        backends=["math", "efficient", "cudnn", "fav2"],
    ),
    # Fig. 7 bottom: seven attention variants at 16k tokens, forward and backward.
    "fig7_bottom": dict(
        decoding=False,
        mods=["noop", "causal", "alibi", "sliding_window", "prefix_lm", "softcap", "document_mask"],
        seq_lens=[16384],
        backends=["math", "efficient", "cudnn", "fav2"],
    ),
    # Fig. 8 left: decoding one query token, key/value length 1k to 132k.
    # (At 132k the 256 MiB budget only fits the GQA shape, as in the paper's figure.)
    "fig8_left": dict(
        decoding=True,
        mods=["noop"],
        seq_lens=[1024, 4096, 16384, 65536, 131072],
        backends=["math", "fakv"],
    ),
    # Fig. 8 right: decoding one query token against a 16k key/value cache, four variants.
    "fig8_right": dict(
        decoding=True,
        mods=["noop", "causal", "alibi", "softcap"],
        seq_lens=[16384],
        backends=["math", "efficient", "cudnn", "fakv"],
    ),
}

# Fig. 12: paged attention overhead, the two sweeps of attention-gym's latency script.
PAGED_SETTINGS = ["change_max_seq_len", "change_page_size"]
PAGED_REPEATS = 3


def batch_size(kv_heads: int, kv_len: int) -> int:
    """Batch size the benchmark script derives from the key/value budget (bfloat16)."""
    head_bytes = 2 * HEAD_DIM
    return (KV_SIZE_MIB * 1024 * 1024) // (kv_heads * kv_len * head_bytes * 2)


def n_configs(section: str) -> int:
    spec = SECTIONS[section]
    return sum(
        len(spec["mods"])
        for _, kv_heads in HEADS
        for n in spec["seq_lens"]
        if batch_size(kv_heads, n) > 0
    )
