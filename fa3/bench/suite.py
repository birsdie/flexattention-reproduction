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
#   fav3                     : FlashAttention-3 from the prebuilt `flash_attn_3` package. The
#                              paper used an experimental commit (c1d146c) built from source.
# FlashAttention-3's package needs PyTorch 2.9 or newer and FlashAttention-2 ships none for
# it, so each has its own environment. FlexAttention and cuDNN run in both, which shows
# how much of a difference the PyTorch version alone makes.
CAUSAL = dict(decoding=False, mods=["causal"], seq_lens=[1024, 4096, 16384, 65536])
VARIANTS = dict(
    decoding=False,
    mods=["noop", "causal", "alibi", "sliding_window", "prefix_lm", "softcap", "document_mask"],
    seq_lens=[16384],
)
SECTIONS = {
    # Fig. 7 top: causal mask, forward and backward, sequence length 1k to 64k.
    "fig7_top": dict(CAUSAL, backends=["cudnn", "fav2"], env="main"),
    "fig7_top_fa3": dict(CAUSAL, backends=["cudnn", "fav3"], env="fa3"),
    # Fig. 7 bottom: seven attention variants at 16k tokens, forward and backward.
    "fig7_bottom": dict(VARIANTS, backends=["cudnn", "fav2"], env="main"),
    "fig7_bottom_fa3": dict(VARIANTS, backends=["cudnn", "fav3"], env="fa3"),
}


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
