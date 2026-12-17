# Reproducing FlexAttention's benchmarks

Reproduction for a CENG526 paper presentation of

> Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, Horace He.
> *Flex Attention: A Programming Model for Generating Optimized Attention Kernels.*
> MLSys 2025. [arXiv:2412.05496](https://arxiv.org/abs/2412.05496)

FlexAttention itself ships inside PyTorch (`torch.nn.attention.flex_attention`), so nothing
is re-implemented here. This repository runs the authors' own kernel benchmark and their
gpt-fast inference framework on one NVIDIA H100 and compares the numbers with the paper's.

Authors' code used:
[`benchmarks/transformer/score_mod.py`](https://github.com/pytorch/pytorch/blob/v2.8.0/benchmarks/transformer/score_mod.py)
from PyTorch, [attention-gym](https://github.com/meta-pytorch/attention-gym) (`attn-gym==0.0.4`),
and [gpt-fast](https://github.com/meta-pytorch/gpt-fast) at the commits before and after it
adopted FlexAttention.

## Repositories used

| Repository | Version used | What it was used for |
|---|---|---|
| [pytorch/pytorch](https://github.com/pytorch/pytorch) | [v2.8.0](https://github.com/pytorch/pytorch/tree/v2.8.0) (2.9.1 for the FlashAttention-3 runs) | FlexAttention itself, the SDPA baselines and the authors' kernel benchmark [`score_mod.py`](https://github.com/pytorch/pytorch/blob/v2.8.0/benchmarks/transformer/score_mod.py) (Fig. 7 and 8) |
| [Dao-AILab/flash-attention](https://github.com/Dao-AILab/flash-attention) | [2.8.3.post2](https://github.com/Dao-AILab/flash-attention/releases/tag/v2.8.3.post2) and `flash_attn_3` 3.0.1 | The FlashAttention-2, FlashDecoding and FlashAttention-3 baselines (Fig. 7 and 8) |
| [meta-pytorch/gpt-fast](https://github.com/meta-pytorch/gpt-fast) | [`32971d3`](https://github.com/meta-pytorch/gpt-fast/tree/32971d3129541c5bfb4f715abc33d1c5f408d204) (SDPA) and [`7dd5661`](https://github.com/meta-pytorch/gpt-fast/tree/7dd5661e2adf2edd6a1042a2732dcd3a94064ad8) (FlexAttention) | Whole-model inference with Llama 3.1-8B and the 7B models (Fig. 11) |
| [meta-pytorch/attention-gym](https://github.com/meta-pytorch/attention-gym) | [0.0.4](https://pypi.org/project/attn-gym/0.0.4/) | Ready-made attention rules and the paged attention latency test (Fig. 7 and 12) |

## What is reproduced

| Paper figure | What it measures | How it is measured here |
|---|---|---|
| Fig. 7 | Forward and backward kernel speed: causal mask at 1k-64k tokens, and 7 variants at 16k tokens, with and without grouped-query attention (GQA) | the authors' `score_mod.py` |
| Fig. 8 | Decoding speed for one query token, against FlashDecoding | the authors' `score_mod.py` |
| Fig. 12 | Latency overhead of paged attention | attention-gym's `paged_attention/latency.py` |
| Fig. 9 | Numerical error against a float64 reference | `bench/numeric_accuracy.py` (written for this reproduction) |
| Fig. 11, single GPU | SDPA and FlexAttention throughput in gpt-fast, 1k–16k context | Llama 3.1-8B, with Mistral-7B and CodeLlama-7B as additional comparisons |

Not reproduced: Fig. 10 (torchtune fine-tuning of Llama 3-8B) and the 70B half of Fig. 11
(four GPUs). FlashAttention-3 was added in a separate run (`bash run.sh fa3`) with the prebuilt
package `flash_attn_3` 3.0.1; the paper used an experimental source build (commit `c1d146c`).

## Hardware and software

| | This reproduction | Paper (Section 6.1, Table 1) |
|---|---|---|
| GPU | 1 x NVIDIA H100 80GB HBM3, power limit 700 W | NVIDIA H100, power capped at 650 W, memory bandwidth limited to 2.4 TB/s |
| Host | 16 CPU cores, 196 GB RAM, Ubuntu 24.04.4, kernel 6.11.0-1016-nvidia | not stated |
| NVIDIA driver | 580.159.04 | not stated |
| Python | 3.12.3 | not stated |
| PyTorch | 2.8.0+cu128 (CUDA runtime 12.8); 2.9.1+cu128 for FlashAttention-3 | not stated (preprint of December 2024) |
| Triton | 3.4.0; 3.5.1 with PyTorch 2.9.1 | not stated |
| cuDNN | 9.10.2 | 9.1.1 |
| FlashAttention | `flash-attn` 2.8.3.post2 (FlashAttention-2 and FlashDecoding), `flash_attn_3` 3.0.1 | FlashAttention-2, FlashDecoding, and FlashAttention-3 at commit `c1d146c` |
| attention-gym | 0.0.4 | not stated |
| gpt-fast (Fig. 11) | commit `32971d3` (SDPA) and commit `7dd5661` (FlexAttention) | gpt-fast with SDPA and with FlexAttention, versions not stated |
| Models (Fig. 11) | Llama 3.1-8B, Mistral-7B-v0.1 and CodeLlama-7B-Python, bfloat16, batch size 1 | Llama 3.1-8B (one H100) and Llama 3.1-70B (four H100s) |

The environment files are `results/env.json`, `results/fa3/env_fa3.json`, `results/env_e2e.json`,
`results/newtokens/env_e2e.json`, [the Llama context run](results/llama31/env_e2e.json)
and [the Llama output-length run](results/llama31_newtokens/env_e2e.json).
The Llama run used sentencepiece 0.2.3, tiktoken 0.14.0, blobfile 4.0.0,
safetensors 0.8.0 and huggingface_hub 2.7.0.

## Run it

```bash
bash run.sh kernels   # attention kernels: Fig. 7, 8, 9, 12 (17.5 minutes on the H100)
bash run.sh fa3       # Fig. 7 with FlashAttention-3 (21 minutes, including its environment)
bash run.sh llama31   # Fig. 11 on Llama 3.1-8B (28 minutes with the environment cached)
bash run.sh llama31_newtokens  # Llama at 16k with four output lengths (13 minutes with cached weights)
bash run.sh e2e       # additional 7B models (57 minutes, downloads 26 GB of weights)
bash run.sh newtokens # the same at 16k context, by number of generated tokens (8 minutes after e2e)
```

For `llama31` and `llama31_newtokens`, use a Hugging Face account with access to
[Meta Llama 3.1-8B](https://huggingface.co/meta-llama/Llama-3.1-8B).
Authenticate on the GPU host with a saved Hugging Face login or supply `HF_TOKEN` through
the environment. Keep credentials out of the submission. The script downloads the
base checkpoint at revision `d04e592bb4f6aa9cfee91e2e20afa771667e1d4b` and converts it locally.
The other three commands run independently of Llama access.

`run.sh` creates a cached Python environment from `requirements.txt` and installs
the prebuilt FlashAttention package. The kernel benchmark starts `bench/run_suite.py`.
Inference runs also install `requirements-e2e.txt`. The commands `llama31`, `e2e` and
`newtokens` launch `e2e/run_e2e_llama31.py`, `e2e/run_e2e.py` and
`e2e/run_e2e_newtokens.py`, respectively. The Mistral sweep reuses weights from `e2e`.
The command `llama31_newtokens` starts `e2e/run_e2e_llama31_newtokens.py` and can reuse
the converted checkpoint from `llama31`. It collects fresh measurements for all four
output lengths, including 256 tokens.
The scripts reuse completed measurements in the local cache. Set `FLEXREPRO_STATE`
to a fresh directory for an independent run.

For the kernel experiments we used the settings in Section 6.2, including key/value size 256 MiB, head dimension 64,
bfloat16, 16 query heads with 16 (MHA) or 2 (GQA) key/value heads. They are listed in
`bench/suite.py`. Every configuration is measured in 3 separate processes and the tables
report the median. Between repeats, FlexAttention's forward time varied by 0.6% (median
over configurations) and at most 2.5%.

To rebuild the tables and figures from the saved measurements, on any machine:

```bash
python3 bench/summarize.py --results results
python3 fa3/bench/summarize.py --results results/fa3
python3 e2e/summarize_e2e.py --results results
python3 e2e/summarize_e2e.py --results results/llama31
python3 e2e/check_llama31.py
python3 e2e/summarize_e2e_llama31_newtokens.py --results results/llama31_newtokens
python3 figures/llama31_request_time.py  # requires Matplotlib
python3 e2e/summarize_e2e_newtokens.py --results results/newtokens
uv run --isolated --no-project --with matplotlib --with numpy python figures/make_figures.py
```

Files in `results/`: `raw.csv` (every measurement), `medians.csv`, `paged.csv`,
`numeric.csv`, `env.json`, `summary.md` (all tables), `run.log` (the run's full output).
For the end-to-end part: `e2e.csv` (every sample), `e2e_medians.csv`, `env_e2e.json`,
`summary_e2e.md`, `run_e2e.log`. For the Mistral generated-token sweep, the same file names in
`results/newtokens/` (its log is `run.log`).

## Results next to the paper's

A speedup is the baseline's time divided by FlexAttention's time, so values above 1x mean
FlexAttention is faster. The paper states ranges in its text (Sections 6.2 and 6.4); its
figures give bars without numbers. Ranges are compared first; the bars are compared below.

| Claim | Paper | This reproduction |
|---|---|---|
| Causal mask, forward, vs FlashAttention-2 (1k-64k tokens) | 1.00x-1.22x | 1.02x-1.28x |
| Causal mask, backward, vs FlashAttention-2 (1k-64k tokens) | 0.86x-1.05x | 1.00x-1.07x |
| Variants FlashAttention-2 supports, forward and backward, 16k tokens | 0.68x-1.43x | 0.72x-1.47x |
| Causal mask, forward, vs FlashAttention-3 (1k-64k tokens) | 0.77x-0.97x (read from the bars of Fig. 7) | 0.69x-0.83x |
| Causal mask, backward, vs FlashAttention-3 (1k-64k tokens) | 0.58x-0.82x (read from the bars of Fig. 7) | 0.56x-0.82x |
| Variants FlashAttention-3 supports, 16k tokens | 0.58x-0.88x forward, 0.45x-0.78x backward (read from the bars of Fig. 7) | 0.40x-0.83x forward, 0.48x-0.75x backward |
| Variants without native support, vs SDPA with an itemized mask | 5.49x-8.00x | 6.14x-8.45x for ALiBi and prefix LM vs the memory-efficient kernel (see difference 4) |
| Decoding one token, vs FlashDecoding | 0.93x-1.45x | 0.98x-1.61x |
| Decoding one token, GQA + ALiBi, vs FlashDecoding (the paper's outlier) | 5.37x | 7.80x |
| Paged attention overhead | under 1% on average | +0.92% on average (-0.29% to +3.19% over 96 measurements) |
| Numerical error (Fig. 9) | no additional error | FlexAttention's RMSE equals the FlashAttention kernels' (bfloat16, no mask: 8.27e-05 for both) |
| gpt-fast inference on Llama 3.1-8B, one H100 ([Fig. 11](https://arxiv.org/pdf/2412.05496#page=10)) | 1.22×–2.04× | 1.00×–1.56× including prefill and 0.99×–1.24× for decoding alone, with 256 generated tokens. The separate Llama sweep reached 1.97× at 16k with 64 new tokens. |

![The paper's stated ranges next to this reproduction](figures/claims_vs_paper.png)

### Figures 7 and 8 side by side

The paper's bars were read from the vector graphics of its PDF and redrawn next to these
measurements on the same scale. The ratios recovered this way match the ranges in the paper's text.
All values are in `figures/paper_comparison/compare_values.csv`; the backward pass and
decoding charts are in the same folder.

![Causal mask, forward, paper and reproduction](figures/paper_comparison/compare_causal_fwd.png)

![Seven variants, forward, paper and reproduction](figures/paper_comparison/compare_variants_fwd.png)

### Fig. 7: forward and backward speed

Causal mask, sequence length 1k to 64k. FlexAttention reaches 284 to 419 TFLOPS forward
without GQA and 295 to 427 TFLOPS with GQA.

![Kernel speed on a causal mask by sequence length](figures/fig7_causal_seqlen.png)

Seven variants at 16k tokens. FlexAttention is slowest relative to FlashAttention-2 on the
document mask (0.72x forward) and fastest on the sliding window (1.40x to 1.47x forward),
the same two ends as the paper's 0.68x-1.43x range.

![Kernel speed of seven attention variants at 16k tokens](figures/fig7_variants_16k.png)

#### FlashAttention-3

A separate run on the same H100 (`results/fa3/`). Forward speed on the causal mask in
TFLOPS, 16 query and 16 key/value heads. FlashAttention-3 needs PyTorch 2.9 or newer, so it
ran with 2.9.1; the last column compares it with FlexAttention on that same version.

| Tokens | FlashAttention-2 | FlexAttention | cuDNN | FlashAttention-3 | FlexAttention / FlashAttention-3 |
|---|---|---|---|---|---|
| 1k | 281 | 288 | 372 | 347 | 0.83x |
| 4k | 316 | 380 | 505 | 527 | 0.71x |
| 16k | 328 | 408 | 568 | 589 | 0.69x |
| 64k | 328 | 422 | 563 | 591 | 0.72x |

FlashAttention-3 could not run ALiBi or prefix LM; FlexAttention ran both. All other
tables are in `results/fa3/summary.md`.

### Fig. 8: decoding one query token

![Decoding throughput](figures/fig8_decoding.png)

### Fig. 12: paged attention

![Paged and non-paged latency](figures/fig12_paged.png)

### Fig. 11: a whole model in gpt-fast

The primary comparison uses **Llama 3.1-8B** on one H100, matching the model and
GPU count in [Figure 11](https://arxiv.org/pdf/2412.05496#page=10).
The two earlier runs give additional context for interpreting the result.

- **Mistral-7B-v0.1** (Apache-2.0) has the layer shapes of Llama 3.1-8B: 32 layers, width
  4096, 32 query heads and 8 key/value heads (GQA). Its vocabulary is smaller.
- **CodeLlama-7B-Python** (Llama 2 licence) has 32 key/value heads (MHA), so it provides
  a comparison with a different head layout. Other model details also differ.

gpt-fast is run unmodified at two commits: `32971d3`, the last one that calls
`F.scaled_dot_product_attention`, and `7dd5661`, the merge that replaced that call with
`flex_attention`. Only `model.py`, `generate.py` and one line of `eval.py` differ between
them (printed at the top of `results/run_e2e.log`). Each configuration is one fresh process
with gpt-fast's `--compile --compile_prefill`: a synthetic prompt fills the context up to
the last 256 tokens, 256 tokens are generated, the first pass compiles and the next 5 are
measured. Tables give the median of those five samples. Difference 14 describes one
CodeLlama prefill that ran without compilation.

Two speeds are reported. "Decoding" is the token-by-token loop alone, timed around
gpt-fast's `decode_n_tokens`. "Printed" is the number gpt-fast itself prints: new tokens
divided by the time of prefill plus decoding.

#### Llama 3.1-8B on one H100

![Llama 3.1-8B on one H100, paper and reproduction](figures/paper_comparison/compare_inference.png)

The paper's bars were read from the vector graphics of its Figure 11 (one-GPU half). The
reproduction bars are the "including prefill" speeds below. The paper's bars give 2.047× at 16k;
the chart shows the 2.04× stated in its text. The paper does not state its reply length or
whether prefill is timed, so the speedups are easier to compare than the bar heights.

All ten configurations completed with compiled prefill. At 16k, each request had a
16,128-token prompt and 256 generated tokens. The first token comes from prefill,
leaving 255 iterations in the decoding loop. The prefill estimate uses the whole
generation time minus the decoding loop, so it includes small timing overheads.

| Total context | SDPA decode tok/s | Flex decode tok/s | Decode speedup | SDPA including prefill tok/s | Flex including prefill tok/s | Speedup including prefill |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 | 169.3 | 168.3 | 0.99× | 167.3 | 166.6 | 1.00× |
| 2,048 | 162.2 | 166.9 | 1.03× | 157.0 | 162.5 | 1.04× |
| 4,096 | 156.7 | 164.9 | 1.05× | 143.6 | 155.1 | 1.08× |
| 8,192 | 145.8 | 160.3 | 1.10× | 116.8 | 140.1 | 1.20× |
| 16,384 | 122.3 | 151.1 | **1.24×** | 72.9 | 113.8 | **1.56×** |

At 16k, prefill fell from 1.43 s to 0.56 s and reported peak memory fell from
27.2 GB to 24.5 GB. The measured gain increased with context length, as in the
paper. We did not reach its 2.04× peak. Ratios use medians before display rounding.

[Samples](results/llama31/e2e.csv) · [Medians](results/llama31/e2e_medians.csv) ·
[Recorded summary](results/llama31/summary_e2e.md) · [Failures](results/llama31/e2e_failures.csv)

The original summary compares sampled tokens from the compilation pass. For the
timed samples, `python3 e2e/check_llama31.py` compares each implementation at
the same context and sample index. The first 16 token IDs agreed in 18 of 25 pairs,
including 3 of 5 at 16k. The cause of the differences is unresolved. These are
throughput measurements and do not establish equivalent model outputs.

#### Llama 3.1-8B at fixed total context

**Short replies gave the largest speedup.** We kept the total at 16,384 tokens
and shortened the synthetic prompt as the reply grew. Both implementations used
the same checkpoint, the same gpt-fast versions and compiled prefill. Each setting
used one process per implementation, one warm-up and five timed samples.

| Prompt tokens | Generated tokens | Predicted with prefill | Measured with prefill | Decoding alone |
|---:|---:|---:|---:|---:|
| 16,320 | 64 | 1.99× | **1.97×** | 1.24× |
| 16,256 | 128 | 1.76× | **1.75×** | 1.24× |
| 16,128 | 256 | 1.56× | **1.55×** | 1.23× |
| 15,360 | 1,024 | 1.34× | **1.32×** | 1.22× |

Before this run we estimated request time for each implementation using
`prefill seconds + (generated tokens − 1) / decoding tokens per second`.
We used [the earlier Llama medians at 16k](results/llama31/e2e_medians.csv)
and divided the SDPA estimate by the FlexAttention estimate. The largest
absolute error was 0.0211× before rounding. The repeated 256-token measurement
gave 1.55×, close to the earlier 1.56×.

![Llama request time split into prefill and decoding](figures/llama31_request_time.svg)

The bars split the median-duration request into its two measured parts.
Single seed, five timed requests per configuration. With SDPA, prompt processing
accounted for 73% of that request with 64 new tokens and 14% with 1,024.
At 64 tokens FlexAttention reduced prefill from 1.43 s to 0.57 s. Decoding sped up
less, so it limited the overall gain on longer replies.

The 1.97× result approaches the paper’s 2.04× peak. The authors’ prompt and
output lengths and timing boundary are unknown. This experiment measures
sensitivity to the prompt/output split and cannot establish their exact settings.
As a limited output check, the first 16 token IDs matched in 14 of 20 paired
timed samples. This does not establish output equivalence or text quality.

[Samples](results/llama31_newtokens/e2e.csv) · [Medians](results/llama31_newtokens/e2e_medians.csv) ·
[Summary](results/llama31_newtokens/summary_e2e.md) · [Failures](results/llama31_newtokens/e2e_failures.csv) ·
[Vector figure](figures/llama31_request_time.pdf)

#### Additional comparisons on 7B models

Mistral-7B (GQA, 32 query heads over 8 key/value heads):

| Context | SDPA decoding tok/s | FlexAttention decoding tok/s | Decoding speedup | SDPA printed tok/s | FlexAttention printed tok/s | Printed speedup | Prefill s (SDPA / Flex) | Peak GPU memory GB (SDPA / Flex) |
|---|---|---|---|---|---|---|---|---|
| 1k | 179.7 | 178.3 | 0.99x | 177.6 | 176.5 | 0.99x | 0.02 / 0.02 | 14.9 / 14.9 |
| 2k | 171.8 | 177.9 | 1.04x | 166.2 | 173.2 | 1.04x | 0.06 / 0.04 | 15.3 / 15.2 |
| 4k | 166.8 | 174.0 | 1.04x | 152.6 | 163.8 | 1.07x | 0.15 / 0.10 | 16.2 / 16.1 |
| 8k | 152.6 | 168.5 | 1.10x | 121.9 | 147.5 | 1.21x | 0.43 / 0.22 | 17.9 / 17.2 |
| 16k | 127.7 | 158.9 | **1.24x** | 75.4 | 119.5 | **1.59x** | 1.40 / 0.54 | 22.4 / 19.8 |

CodeLlama-7B (MHA, 32 key/value heads):

| Context | SDPA decoding tok/s | FlexAttention decoding tok/s | Decoding speedup | SDPA printed tok/s | FlexAttention printed tok/s | Printed speedup | Prefill s (SDPA / Flex) | Peak GPU memory GB (SDPA / Flex) |
|---|---|---|---|---|---|---|---|---|
| 1k | 184.4 | 183.5 | 1.00x | 182.4 | 181.7 | 1.00x | 0.02 / 0.02 | 14.4 / 14.4 |
| 2k | 177.6 | 177.5 | 1.00x | 171.8 | 173.0 | 1.01x | 0.05 / 0.04 | 15.1 / 15.1 |
| 4k | 164.9 | 167.2 | 1.01x | 151.6 | 158.5 | 1.05x | 0.14 / 0.09 | 16.6 / 16.6 |
| 8k | 147.7 | 150.7 | 1.02x | 119.5 | 60.4 (*) | not like for like (*) | 0.42 / 2.55 (*) | 20.0 / 48.1 (*) |
| 16k | 116.8 | 124.8 | **1.07x** | 72.2 | 100.2 | **1.39x** | 1.37 / 0.51 | 27.5 / 25.3 |

(*) FlexAttention's prefill ran uncompiled in this one configuration; see difference 14.

![Tokens per second in gpt-fast with SDPA and with FlexAttention](figures/fig11_e2e_gptfast.png)

What the measurements show:

- The gain grows with context length, as in the paper: nothing at 1k, where attention is a
  small part of each token's work, and the most at 16k.
- At 16k, FlexAttention's prefill of the prompt is 2.6x to 2.7x faster on the two models (1.40 s
  to 0.54 s on Mistral-7B), and it needs 2.3 to 2.7 GB less GPU memory.
- The decoding loop gains more with GQA (1.24x on Mistral-7B) than without (1.07x on
  CodeLlama-7B).

#### Mistral-7B at fixed total context

Because prefill gains much more than decoding, gpt-fast's printed speedup must depend on
the length of the generation. A second run measured this on Mistral-7B at 16k context: the
prompt fills the context up to 64, 128, 256 or 1,024 generated tokens. The "predicted"
column was fixed before that run, from the first run's medians at 256 tokens (prefill time
plus tokens divided by decoding speed, for each version).

| Generated tokens | SDPA printed tok/s | FlexAttention printed tok/s | Printed speedup | Predicted | Prefill s (SDPA / Flex) | Decoding speedup |
|---|---|---|---|---|---|---|
| 64 | 33.6 | 67.2 | **2.00x** | 2.02x | 1.40 / 0.55 | 1.25x |
| 128 | 53.1 | 94.9 | **1.79x** | 1.79x | 1.41 / 0.55 | 1.25x |
| 256 | 75.1 | 119.4 | **1.59x** | 1.58x | 1.40 / 0.54 | 1.25x |
| 1,024 | 109.2 | 147.8 | **1.35x** | 1.35x | 1.34 / 0.51 | 1.25x |

![Printed speedup by number of generated tokens](figures/fig11b_new_tokens.png)

The measured values follow the prediction within 0.02x, and the 256-token setting repeats
the first run's 1.59x. With 64 generated tokens the speedup is 2.00x, next to the paper's
2.04x at the same context length.

The figures use the results tables above and the raw Llama request timings. See [figure captions](figures/captions.md).

## Differences from the paper, and what explains them

Explanations marked "likely" are inferences; they were not isolated by an experiment.

1. **Newer software.** The paper is a December 2024 preprint; this run uses PyTorch 2.8.0
   (August 2025), cuDNN 9.10.2 instead of 9.1.1, and `flash-attn` 2.8.3. FlexAttention's
   kernel templates, the Triton compiler and the baselines all changed in between. This is
   the likely reason the ranges are close to the paper's but not identical, for example
   1.02x-1.28x instead of 1.00x-1.22x on the causal forward pass.
2. **GPU limits.** The paper's H100s were capped at 650 W and 2.4 TB/s of memory bandwidth.
   This H100 runs at 700 W: unmasked decoding reads 2.4 to 2.6 TB/s here, at or above the
   paper's cap. Absolute TFLOPS and TB/s are therefore not expected to match bar for bar;
   ratios between kernels on the same GPU are the fair comparison.
3. **FlashAttention-3 is a newer build, in its own environment.** The package needs PyTorch
   2.9 or newer and FlashAttention-2 has none for that version, so the two baselines use
   PyTorch 2.9.1 and 2.8.0. FlexAttention and cuDNN ran in both as a control: their times
   differ by about 3% or less, except FlexAttention's ALiBi forward pass (7-8% slower on 2.9.1). The
   PyTorch version therefore does not explain FlashAttention-3's lead. Unlike the paper's
   Table 1, release 3.0.1 also supports softcap. The largest gap is on the document mask
   (FlexAttention at 0.40x-0.44x forward).
4. **Masked SDPA baselines.** The paper gives one range, 5.49x-8.00x, for variants that
   SDPA can only run with an itemized mask. Here the result depends on which kernel and
   which variant is meant:
   - ALiBi and prefix LM vs the memory-efficient kernel: 6.14x-8.45x, which matches.
   - ALiBi and prefix LM vs the cuDNN kernel: 2.05x-3.62x. cuDNN's attention is much faster
     in this version than the memory-efficient kernel.
   - Sliding window (512 of 16k tokens): 16.1x-74.0x. FlexAttention skips the 96% of
     blocks that are fully masked, while a dense kernel with an itemized mask computes all
     of them. The paper does not say which variants and kernels its range covers.
5. **cuDNN and FlashAttention-3 are the fastest kernels on plain attention.** With no mask or
   a causal mask, FlexAttention runs at 0.69x-0.89x of SDPA's cuDNN backend (forward and
   backward). On the causal mask FlashAttention-3 is faster still, except forward at 1k
   tokens without GQA, where cuDNN leads. The
   paper's text does not quantify this comparison.
6. **Baselines that could not be measured.** Recorded as "not measured" and listed at the
   end of `results/summary.md`:
   - SDPA math (unfused): out of memory at 16k tokens and above, and for every GQA shape
     in training, because it builds the full score matrix (32 GiB to 512 GiB).
   - SDPA memory-efficient: no kernel for GQA ("both fused kernels require query, key and
     value to have the same num_heads").
   - SDPA on the document mask: the script feeds it nested tensors, which this PyTorch
     version rejects.
   - SDPA cuDNN in decoding, SDPA on softcap, FlashAttention-2 on prefix LM: not supported.

   These gaps are themselves an instance of the paper's "software lottery" argument.
7. **Decoding.** Softcap is 1.59x-1.61x faster than FlashDecoding here, above the paper's
   1.45x upper end. The GQA + ALiBi outlier reproduces and is larger (7.80x vs 5.37x): as
   in the paper, FlashDecoding is slow on that combination, 0.25 TB/s against about 2 TB/s
   for FlexAttention.
8. **Decoding throughput is recomputed.** `score_mod.py` v2.8.0 reports a block-mask
   sparsity of -127 or -64 when the query is one token (see the `sparsity` column of
   `results/raw.csv`), which inflates the TB/s it prints 128-fold. `bench/summarize.py`
   recomputes the throughput from the bytes read and written. Speedups are unaffected.
9. **Paged attention sweep.** attention-gym's script measures the variants none, causal,
   relative bias and head bias with page sizes 64 to 256; the paper's Fig. 12 shows none,
   causal, ALiBi and softcap with page sizes 16 to 256, plus FlashAttention-2. The average
   overhead matches the paper's claim; the causal variant at short lengths is above 1%
   (up to 2.8% at 2k tokens).
10. **Fig. 9 uses its own script.** The paper publishes none; shapes and variants are this
    reproduction's choice (batch 2, 16 heads, 2048 tokens, head dimension 64).
11. **Figure 11 scope.** We measured Llama 3.1-8B on one H100, using the native
    gpt-fast configuration and synthetic prompts. The four-GPU 70B comparison remains
    outside this reproduction. For the separate Mistral benchmark the position table
    was extended from 2,048 to 16,384. Mistral uses a vocabulary of 32,000 versus
    128,256 for Llama 3.1-8B.
12. **Generation length and the remaining gap.** At 16k with 256 generated tokens,
    Llama reached 1.56× and Mistral reached 1.59× including prefill. Switching to the
    paper's model therefore left a similar gap to 2.04×. The separate Mistral sweep
    measured 2.00× with 64 generated tokens and 1.35× with 1,024. This makes the
    mix of prompt processing and decoding a plausible explanation. On Llama we measured
    1.97× with 64 tokens and 1.32× with 1,024. Figure 11 does not specify the prompt/output split
    or whether the reported throughput includes prefill.
13. **Where the gain comes from.** Measured: the gain is larger with GQA and larger in
    prefill than in decoding. Likely explanation, read from the two versions of `model.py`
    and not isolated by an experiment: the SDPA version copies the 8 key/value heads into
    32 with `repeat_interleave` at every step and applies a boolean mask over the whole
    key/value cache, while FlexAttention reads the 8 heads directly and skips the blocks
    its causal BlockMask marks as empty.
14. **One compiler stall.** CodeLlama-7B with FlexAttention at 8k context and
    `--compile_prefill` made no progress for 10 minutes: the process sat at 0% GPU inside
    Triton's LLVM backend (`llvm::getShuffleDemandedElts`). That process was stopped by
    hand; `e2e/run_e2e.py` then ran its built-in retry without `--compile_prefill`
    (it would have done the same on its own after its 40-minute limit). The decoding speed
    of that retry is valid. Its prefill is not comparable: uncompiled, FlexAttention falls
    back to a dense implementation that took 2.55 s and 48.1 GB instead of about 0.2 s and
    17 GB. The same model at 16k compiled normally. FlexAttention's speed depends on
    compilation succeeding, which SDPA's does not.
15. **Compilation takes longer with FlexAttention.** The first pass (compilation plus one
    generation) took 111 to 148 s with FlexAttention and 91 to 119 s with SDPA.
16. **GQA group size must be a power of 2.** A quick check with a tiny random model of 6
    query heads over 2 key/value heads failed in FlexAttention's decoding kernel with
    "Number of shared query heads sharing the same KV head must be power of 2"
    (`results/run_e2e.log`). The real models have 4 and 1 query heads per key/value head.
17. **Sampled outputs on the 7B models.** Both versions get the same prompt and random seed.
    For the compilation passes of the 7B models, in 8 of the 10
    pairs the first 16 sampled tokens are identical. On Mistral-7B at 2k they diverge after
    7 tokens, and on CodeLlama-7B at 8k (the uncompiled prefill) from the first token.
    Sampling at temperature 0.8 turns a rounding difference in bfloat16 into a different
    token, which is the likely cause; this is a sanity check, not a proof of equal output.

## Which code is AI-generated

| File | Origin |
|---|---|
| `third_party/pytorch_benchmarks/score_mod.py` | The authors' benchmark, copied unmodified from PyTorch v2.8.0 |
| attention-gym's `paged_attention/latency.py` (installed with `attn-gym==0.0.4`) | The authors' code, used as installed |
| `run.sh`, `requirements.txt` | AI-generated by Claude. Codex added the Llama command. |
| `e2e/run_e2e_llama31_newtokens.py`, `e2e/summarize_e2e_llama31_newtokens.py`, `figures/llama31_request_time.py` | Codex adapted the previous scripts for the Llama output-length sweep and generated the latency chart. |
| `e2e/run_e2e_llama31.py`, `e2e/check_llama31.py` | Codex adapted the Claude runner for gated Llama weights and wrote the timed-sample audit. |
| `bench/suite.py`, `bench/run_suite.py`, `bench/worker.py` | AI-generated (Claude): choose the paper's settings, call the authors' functions, save rows |
| `fa3/` (except `third_party/`) | AI-generated (Claude): the same scripts with FlashAttention-3 as a baseline and a second environment |
| `bench/numeric_accuracy.py` | AI-generated (Claude): the paper publishes no script for Fig. 9 |
| `bench/summarize.py` | AI-generated (Claude): medians, speedups, tables |
| gpt-fast at commits `32971d3` and `7dd5661` (downloaded by `e2e/run_e2e.py`), including its `scripts/convert_hf_checkpoint.py` | The authors' code, used unmodified |
| `requirements-e2e.txt`, `e2e/run_e2e.py`, `e2e/summarize_e2e.py` | AI-generated (Claude): download, convert, run every configuration, tables |
| `e2e/run_e2e_newtokens.py`, `e2e/summarize_e2e_newtokens.py` | AI-generated (Claude): the same two scripts with the generated-token sweep as their configuration |
| `e2e/gptfast_runner.py` | AI-generated (Claude): calls gpt-fast's `main()` with timers around its `generate` and `decode_n_tokens`, shortens its printed text |
| `figures/paper_comparison/` | AI-generated (Claude): reads the paper's bars and draws the side-by-side charts |
| `figures/make_figures.py`, `figures/orx_figstyle.py`, `figures/captions.md` | AI-generated (Claude); `orx_figstyle.py` is the plot style helper of the tool used to make the figures |

The presentation slides, speaker notes and speaking script were also made with help from AI
(Claude and Codex).

Conventions in the AI-generated code that affect reported numbers:

- Forward TFLOPS use `score_mod.py`'s own formula. Backward TFLOPS assume a backward pass
  costs 2.5 times the forward FLOPs, FlashAttention's benchmark convention; the paper does
  not state its convention. Speedup ratios do not depend on either.
- A baseline that fails on a configuration is recorded as "not measured" and the sweep
  continues.
- Decoding throughput is recomputed as described in difference 8. The run itself used the
  version of `bench/summarize.py` without that correction, so the tables printed in
  `results/run.log` show the uncorrected TB/s; `results/summary.md` is the corrected one.
- `e2e/summarize_e2e.py` here lists the models in the order they were measured; the version
  that ran sorted them by name, so the summary printed at the end of `results/run_e2e.log`
  has CodeLlama-7B first. The numbers are the same.
- `e2e/run_e2e_newtokens.py` is the script of the second end-to-end run with three lines
  changed afterwards so that it can sit beside the first: its own file name, the name of its
  summary script, and `results/newtokens/` as its output folder.
- In the generated-token sweep, SDPA's first measured sample has a slower prefill than the
  other four (about 1.6 s against 1.4 s); medians of the 5 samples are reported.
- The packaged Llama runner differs from the benchmark runner in two paths. It
  hashes its renamed file and writes results to `results/llama31/`. The shared
  summarizer reproduced the recorded Llama medians and summary from the raw CSV.
- The packaged Llama output-length runner uses its own filename for the cache,
  a renamed summary script and the output folder `results/llama31_newtokens/`.
  Its predictions use the earlier Llama timings. Its summary excludes warm-ups.
