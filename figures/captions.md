# Figure captions

## fig7_causal_seqlen

**FlexAttention matches or beats FlashAttention-2 on causal attention at every length, but SDPA cuDNN is faster than both.** Speed from 1k to 64k tokens: (a) MHA forward, (b) GQA forward, (c) MHA backward, (d) GQA backward. OOM: SDPA math ran out of GPU memory. ×: SDPA mem-efficient does not support GQA. One NVIDIA H100 80GB, PyTorch 2.8.0; median of 3 repeats (run-to-run spread of FlexAttention forward time: median 0.6%, worst 2.5%). Backward TFLOPS assume the backward pass costs 2.5x the forward FLOPs.

## fig7_variants_16k

**FlexAttention runs all seven variants at 16k tokens; no other backend shown does.** (a) MHA forward, (b) GQA forward, (c) MHA backward, (d) GQA backward. FlexAttention is slower than FlashAttention-2 in some cases, notably the document mask forward pass, and slower than SDPA cuDNN with no mask or a causal mask. Masked variants in SDPA use an explicit mask. OOM: SDPA math ran out of GPU memory. ×: not supported by that kernel. One NVIDIA H100 80GB, PyTorch 2.8.0; median of 3 repeats (run-to-run spread of FlexAttention forward time: median 0.6%, worst 2.5%). Backward TFLOPS assume the backward pass costs 2.5x the forward FLOPs.

## fig8_decoding

**In one-token decoding, FlexAttention is about level with FlashDecoding or faster, with the largest gap for GQA with ALiBi.** Memory throughput against key/value length with no mask, (a) MHA and (b) GQA, and by variant with a 16k cache, (c) MHA and (d) GQA. SDPA cuDNN could not be measured for decoding and is left out. ×: not supported by that kernel. One NVIDIA H100 80GB, PyTorch 2.8.0; median of 3 repeats (run-to-run spread of FlexAttention forward time: median 0.6%, worst 2.5%).

## fig12_paged

**Paged attention adds little latency over non-paged FlexAttention.** (a) Latency against maximum sequence length at page size 128; (b) against page size at maximum sequence length 8192. Solid: non-paged; hatched: paged; batch 32, 16 heads, head dimension 64. Over all 96 individual paired measurements the overhead averages +0.92% (range -0.29% to +3.19%). One NVIDIA H100 80GB, PyTorch 2.8.0; median of 3 repeats (run-to-run spread of FlexAttention forward time: median 0.6%, worst 2.5%). The quoted spread is for the kernel benchmarks, not these paged runs.

## claims_vs_paper

**The measured speedup ranges sit close to the paper's, except GQA + ALiBi decoding, where the gain is larger (7.80x against 5.37x).** Bands: the paper's stated ranges; dark bars: minimum to maximum over configurations here. The dashed line marks equal speed. The masked-SDPA row uses the memory-efficient kernel only; against SDPA cuDNN with a mask the same ALiBi and prefix LM cases give 2.05x to 3.62x, below the paper's range. One NVIDIA H100 80GB, PyTorch 2.8.0; median of 3 repeats (run-to-run spread of FlexAttention forward time: median 0.6%, worst 2.5%). Backward speedups are time ratios, so the assumed 2.5x FLOP factor does not affect them.

## fig11_e2e_gptfast

**End to end in gpt-fast, FlexAttention's gain over SDPA grows with context and is larger for Mistral-7B (GQA) than for CodeLlama-7B (MHA): at 16k, 1.24x and 1.07x for decoding alone, 1.59x and 1.39x with prefill, against 2.04x in the paper's Fig. 11 (Llama 3.1-8B).** Tokens per second at 1k to 16k context for (a, b) the decoding loop alone and (c, d) gpt-fast's printed number, which includes prefill; labels give FlexAttention/SDPA. Hollow marker: CodeLlama-7B FlexAttention prefill at 8k ran uncompiled after the compiled attempt stalled in the compiler, so that point is not like for like and has no speedup label (dotted segments lead to it). One NVIDIA H100 80GB, PyTorch 2.8.0, bfloat16, batch size 1; medians of 5 samples.

## fig11b_new_tokens

**The printed FlexAttention speedup over SDPA falls from 2.00x at 64 generated tokens to 1.35x at 1024, while the decoding loop alone stays at 1.25x, because prefill gains about 2.6x.** gpt-fast's printed tokens/s (new tokens divided by prefill plus decoding time), FlexAttention over SDPA, against the number of generated tokens, with the prompt filling the rest of the context. The grey curve is the prediction made before this run from the first run's prefill time and decoding speed; the dashed line is the paper's 2.04x at 16k (Llama 3.1-8B), which does not state the generation length. One NVIDIA H100 80GB, PyTorch 2.8.0, bfloat16, batch size 1, Mistral-7B, 16k context, medians of 5 samples.

## llama31_request_time

**Llama 3.1-8B spends a smaller share of each request reading the prompt as the reply grows.** On SDPA, prefill accounts for 73% of the median request with 64 new tokens and 14% with 1,024. Each bar shows the prefill and decoding times of the same median-duration request among five timed requests, following one warm-up. Single seed, one H100 80 GB, PyTorch 2.8.0, BF16, batch size one. Each prompt and reply total 16,384 tokens. The two segment lengths may differ slightly from separately computed component medians.
