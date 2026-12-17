# FlexAttention reproduction: results

Environment: `{"python": "3.12.3", "platform": "Linux-6.11.0-1016-nvidia-x86_64-with-glibc2.39", "torch": "2.8.0+cu128", "cuda_runtime": "12.8", "cudnn": 91002, "gpu": "NVIDIA H100 80GB HBM3", "gpu_count": 1, "gpu_memory_gb": 79.2, "triton": "3.4.0", "flash_attn": "2.8.3.post2", "numpy": "2.5.5", "attn_gym": "0.0.4", "driver": "580.159.04, 700.00 W"}`

## Paper's claims next to this reproduction

| claim | paper | this reproduction |
|---|---|---|
| Causal mask, forward, FlexAttention vs FlashAttention-2 (1k-64k tokens) | 1.00x-1.22x | 1.02x-1.28x (8 configs) |
| Causal mask, backward, FlexAttention vs FlashAttention-2 (1k-64k tokens) | 0.86x-1.05x | 1.00x-1.07x (8 configs) |
| Variants FlashAttention-2 supports, forward and backward, 16k tokens | 0.68x-1.43x | 0.72x-1.47x (24 configs) |
| alibi and prefix LM, forward and backward, vs SDPA memory-efficient with an itemized mask | 5.49x-8.00x | 6.14x-8.45x (4 configs) |
| alibi and prefix LM, forward and backward, vs SDPA cuDNN with an itemized mask | 5.49x-8.00x (the paper gives one range for all masked SDPA kernels) | 2.05x-3.62x (8 configs) |
| sliding window (512 of 16k tokens), forward and backward, vs SDPA with an itemized mask | 5.49x-8.00x (same range; see README) | 16.10x-74.03x (6 configs) |
| Decoding one token, FlexAttention vs FlashDecoding (GQA + alibi excluded) | 0.93x-1.45x | 0.98x-1.61x (16 configs) |
| Decoding one token, GQA + alibi, FlexAttention vs FlashDecoding | 5.37x | 7.80x |
| Paged attention latency overhead over non-paged FlexAttention | <1% on average | +0.92% mean, -0.29% to +3.19% (96 measurements) |

## Measurements

### fig7_bottom: median over repeats

| config | flex fwd TFLOPS | cudnn fwd TFLOPS | efficient fwd TFLOPS | fav2 fwd TFLOPS | math fwd TFLOPS | flex bwd TFLOPS | cudnn bwd TFLOPS | efficient bwd TFLOPS | fav2 bwd TFLOPS | math bwd TFLOPS | fwd flex / cudnn | fwd flex / efficient | fwd flex / fav2 | fwd flex / math | bwd flex / cudnn | bwd flex / efficient | bwd flex / fav2 | bwd flex / math |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| alibi, 16k, MHA (Hq=16, Hkv=16) | 328.3 | 115.3 | 48.3 | 285.4 | n/a | 299.4 | 143.5 | 48.7 | 289.8 | n/a | 2.85x | 6.79x | 1.15x | n/a | 2.09x | 6.14x | 1.03x | n/a |
| causal, 16k, MHA (Hq=16, Hkv=16) | 408.5 | 564.5 | 143.3 | 327.7 | n/a | 324.1 | 444.0 | 103.0 | 304.7 | n/a | 0.72x | 2.85x | 1.25x | n/a | 0.73x | 3.15x | 1.06x | n/a |
| document_mask, 16k, MHA (Hq=16, Hkv=16) | 232.6 | n/a | n/a | 324.4 | n/a | 263.3 | n/a | n/a | 292.9 | n/a | n/a | n/a | 0.72x | n/a | n/a | n/a | 0.90x | n/a |
| noop, 16k, MHA (Hq=16, Hkv=16) | 419.7 | 575.5 | 146.1 | 346.2 | n/a | 334.5 | 481.5 | 110.1 | 316.5 | n/a | 0.73x | 2.87x | 1.21x | n/a | 0.69x | 3.04x | 1.06x | n/a |
| prefix_lm, 16k, MHA (Hq=16, Hkv=16) | 403.9 | 112.5 | 47.8 | n/a | n/a | 322.0 | 141.3 | 48.8 | n/a | n/a | 3.59x | 8.45x | n/a | n/a | 2.28x | 6.60x | n/a | n/a |
| sliding_window, 16k, MHA (Hq=16, Hkv=16) | 269.8 | 8.6 | 3.6 | 193.2 | n/a | 176.5 | 11.0 | 3.7 | 177.2 | n/a | 31.26x | 74.03x | 1.40x | n/a | 16.10x | 47.41x | 1.00x | n/a |
| softcap, 16k, MHA (Hq=16, Hkv=16) | 311.6 | n/a | n/a | 286.7 | n/a | 246.8 | n/a | n/a | 231.0 | n/a | n/a | n/a | 1.09x | n/a | n/a | n/a | 1.07x | n/a |
| alibi, 16k, GQA (Hq=16, Hkv=2) | 344.0 | 115.6 | n/a | 292.1 | n/a | 294.7 | 144.0 | n/a | 292.8 | n/a | 2.98x | n/a | 1.18x | n/a | 2.05x | n/a | 1.01x | n/a |
| causal, 16k, GQA (Hq=16, Hkv=2) | 420.6 | 553.6 | n/a | 334.4 | n/a | 322.0 | 440.1 | n/a | 305.4 | n/a | 0.76x | n/a | 1.26x | n/a | 0.73x | n/a | 1.05x | n/a |
| document_mask, 16k, GQA (Hq=16, Hkv=2) | 241.2 | n/a | n/a | 330.3 | n/a | 305.9 | n/a | n/a | 295.3 | n/a | n/a | n/a | 0.73x | n/a | n/a | n/a | 1.04x | n/a |
| noop, 16k, GQA (Hq=16, Hkv=2) | 426.5 | 568.4 | n/a | 350.6 | n/a | 331.3 | 482.7 | n/a | 319.2 | n/a | 0.75x | n/a | 1.22x | n/a | 0.69x | n/a | 1.04x | n/a |
| prefix_lm, 16k, GQA (Hq=16, Hkv=2) | 415.2 | 114.7 | n/a | n/a | n/a | 319.4 | 143.3 | n/a | n/a | n/a | 3.62x | n/a | n/a | n/a | 2.23x | n/a | n/a | n/a |
| sliding_window, 16k, GQA (Hq=16, Hkv=2) | 270.3 | 8.9 | n/a | 183.6 | n/a | 201.8 | 11.0 | n/a | 188.9 | n/a | 30.48x | n/a | 1.47x | n/a | 18.28x | n/a | 1.07x | n/a |
| softcap, 16k, GQA (Hq=16, Hkv=2) | 328.9 | n/a | n/a | 288.7 | n/a | 245.0 | n/a | n/a | 232.5 | n/a | n/a | n/a | 1.14x | n/a | n/a | n/a | 1.05x | n/a |

### fig7_top: median over repeats

| config | flex fwd TFLOPS | cudnn fwd TFLOPS | efficient fwd TFLOPS | fav2 fwd TFLOPS | math fwd TFLOPS | flex bwd TFLOPS | cudnn bwd TFLOPS | efficient bwd TFLOPS | fav2 bwd TFLOPS | math bwd TFLOPS | fwd flex / cudnn | fwd flex / efficient | fwd flex / fav2 | fwd flex / math | bwd flex / cudnn | bwd flex / efficient | bwd flex / fav2 | bwd flex / math |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| causal, 1k, MHA (Hq=16, Hkv=16) | 283.7 | 372.2 | 135.5 | 278.4 | 6.7 | 177.8 | 209.9 | 94.0 | 178.2 | 16.8 | 0.76x | 2.09x | 1.02x | 42.60x | 0.85x | 1.89x | 1.00x | 10.61x |
| causal, 4k, MHA (Hq=16, Hkv=16) | 380.5 | 505.9 | 139.5 | 316.0 | 6.0 | 274.5 | 360.3 | 102.6 | 263.7 | 17.0 | 0.75x | 2.73x | 1.20x | 63.12x | 0.76x | 2.68x | 1.04x | 16.15x |
| causal, 16k, MHA (Hq=16, Hkv=16) | 407.2 | 564.6 | 143.4 | 326.4 | n/a | 323.9 | 444.6 | 103.0 | 304.9 | n/a | 0.72x | 2.84x | 1.25x | n/a | 0.73x | 3.14x | 1.06x | n/a |
| causal, 64k, MHA (Hq=16, Hkv=16) | 419.3 | 573.8 | 144.7 | 326.7 | n/a | 334.8 | 468.8 | 94.9 | 316.3 | n/a | 0.73x | 2.90x | 1.28x | n/a | 0.71x | 3.53x | 1.06x | n/a |
| causal, 1k, GQA (Hq=16, Hkv=2) | 295.0 | 383.1 | n/a | 290.5 | n/a | 205.2 | 230.2 | n/a | 195.3 | n/a | 0.77x | n/a | 1.02x | n/a | 0.89x | n/a | 1.05x | n/a |
| causal, 4k, GQA (Hq=16, Hkv=2) | 398.2 | 517.2 | n/a | 324.6 | n/a | 288.5 | 376.9 | n/a | 270.5 | n/a | 0.77x | n/a | 1.23x | n/a | 0.77x | n/a | 1.07x | n/a |
| causal, 16k, GQA (Hq=16, Hkv=2) | 423.0 | 558.3 | n/a | 334.6 | n/a | 324.4 | 440.7 | n/a | 306.4 | n/a | 0.76x | n/a | 1.26x | n/a | 0.74x | n/a | 1.06x | n/a |
| causal, 64k, GQA (Hq=16, Hkv=2) | 426.7 | 563.5 | n/a | 334.0 | n/a | 324.6 | 458.2 | n/a | 313.2 | n/a | 0.76x | n/a | 1.28x | n/a | 0.71x | n/a | 1.04x | n/a |

### fig8_left: median over repeats

| config | flex TB/s | fakv TB/s | math TB/s | flex / fakv | flex / math |
|---|---|---|---|---|---|
| noop, 1k, MHA (Hq=16, Hkv=16) | 2.489 | 2.017 | 0.169 | 1.23x | 14.77x |
| noop, 4k, MHA (Hq=16, Hkv=16) | 2.611 | 2.206 | 0.164 | 1.18x | 15.89x |
| noop, 16k, MHA (Hq=16, Hkv=16) | 2.476 | 2.499 | 0.167 | 0.99x | 14.81x |
| noop, 64k, MHA (Hq=16, Hkv=16) | 2.527 | 2.458 | 0.254 | 1.03x | 9.95x |
| noop, 1k, GQA (Hq=16, Hkv=2) | 2.431 | 2.065 | 0.033 | 1.18x | 73.07x |
| noop, 4k, GQA (Hq=16, Hkv=2) | 2.587 | 2.220 | 0.033 | 1.17x | 77.96x |
| noop, 16k, GQA (Hq=16, Hkv=2) | 2.448 | 2.490 | 0.033 | 0.98x | 73.59x |
| noop, 64k, GQA (Hq=16, Hkv=2) | 2.530 | 2.421 | 0.032 | 1.05x | 78.36x |
| noop, 128k, GQA (Hq=16, Hkv=2) | 2.509 | 2.366 | 0.031 | 1.06x | 81.57x |

### fig8_right: median over repeats

| config | flex TB/s | cudnn TB/s | efficient TB/s | fakv TB/s | math TB/s | flex / cudnn | flex / efficient | flex / fakv | flex / math |
|---|---|---|---|---|---|---|---|---|---|
| alibi, 16k, MHA (Hq=16, Hkv=16) | 1.993 | n/a | 0.148 | 1.498 | 0.083 | n/a | 13.47x | 1.33x | 24.02x |
| causal, 16k, MHA (Hq=16, Hkv=16) | 2.016 | n/a | 0.148 | 1.808 | 0.083 | n/a | 13.64x | 1.11x | 24.36x |
| noop, 16k, MHA (Hq=16, Hkv=16) | 2.492 | n/a | 0.441 | 2.506 | 0.167 | n/a | 5.65x | 0.99x | 14.90x |
| softcap, 16k, MHA (Hq=16, Hkv=16) | 1.948 | n/a | n/a | 1.222 | n/a | n/a | n/a | 1.59x | n/a |
| alibi, 16k, GQA (Hq=16, Hkv=2) | 1.969 | n/a | n/a | 0.252 | 0.017 | n/a | n/a | 7.80x | 118.93x |
| causal, 16k, GQA (Hq=16, Hkv=2) | 1.939 | n/a | n/a | 1.808 | 0.017 | n/a | n/a | 1.07x | 117.13x |
| noop, 16k, GQA (Hq=16, Hkv=2) | 2.461 | n/a | n/a | 2.495 | 0.033 | n/a | n/a | 0.99x | 74.00x |
| softcap, 16k, GQA (Hq=16, Hkv=2) | 1.939 | n/a | n/a | 1.207 | n/a | n/a | n/a | 1.61x | n/a |

Run-to-run spread of FlexAttention forward time, (max - min) / median over repeats: median 0.6%, worst 2.5%.

### fig12_paged: median over repeats (batch 32, 16 heads, head dim 64)

| sweep | variant | page size | max seq len | non-paged ms | paged ms | overhead | repeats |
|---|---|---|---|---|---|---|---|
| change_max_seq_len | causal | 128 | 2048 | 0.0814 | 0.0831 | 2.81% | 3 |
| change_max_seq_len | causal | 128 | 4096 | 0.1239 | 0.1268 | 2.38% | 3 |
| change_max_seq_len | causal | 128 | 8192 | 0.2090 | 0.2128 | 1.73% | 3 |
| change_max_seq_len | causal | 128 | 16384 | 0.3813 | 0.3836 | 0.76% | 3 |
| change_max_seq_len | causal | 128 | 32768 | 0.7203 | 0.7256 | 0.74% | 3 |
| change_max_seq_len | head_bias | 128 | 2048 | 0.1181 | 0.1186 | 0.62% | 3 |
| change_max_seq_len | head_bias | 128 | 4096 | 0.2035 | 0.2052 | 0.41% | 3 |
| change_max_seq_len | head_bias | 128 | 8192 | 0.3750 | 0.3766 | 0.41% | 3 |
| change_max_seq_len | head_bias | 128 | 16384 | 0.7160 | 0.7153 | -0.11% | 3 |
| change_max_seq_len | head_bias | 128 | 32768 | 1.3953 | 1.3991 | 0.27% | 3 |
| change_max_seq_len | noop | 128 | 2048 | 0.1183 | 0.1198 | 0.29% | 3 |
| change_max_seq_len | noop | 128 | 4096 | 0.2036 | 0.2047 | 0.74% | 3 |
| change_max_seq_len | noop | 128 | 8192 | 0.3755 | 0.3778 | 0.61% | 3 |
| change_max_seq_len | noop | 128 | 16384 | 0.7160 | 0.7173 | 0.22% | 3 |
| change_max_seq_len | noop | 128 | 32768 | 1.3970 | 1.4007 | 0.33% | 3 |
| change_max_seq_len | rel | 128 | 2048 | 0.1184 | 0.1207 | 1.49% | 3 |
| change_max_seq_len | rel | 128 | 4096 | 0.2034 | 0.2073 | 1.78% | 3 |
| change_max_seq_len | rel | 128 | 8192 | 0.3745 | 0.3799 | 1.44% | 3 |
| change_max_seq_len | rel | 128 | 16384 | 0.7152 | 0.7197 | 0.50% | 3 |
| change_max_seq_len | rel | 128 | 32768 | 1.3960 | 1.4098 | 0.86% | 3 |
| change_page_size | causal | 64 | 8192 | 0.2084 | 0.2106 | 1.04% | 3 |
| change_page_size | causal | 128 | 8192 | 0.2095 | 0.2133 | 1.85% | 3 |
| change_page_size | causal | 256 | 8192 | 0.2153 | 0.2181 | 1.28% | 3 |
| change_page_size | head_bias | 64 | 8192 | 0.3758 | 0.3750 | 0.09% | 3 |
| change_page_size | head_bias | 128 | 8192 | 0.3744 | 0.3778 | 0.67% | 3 |
| change_page_size | head_bias | 256 | 8192 | 0.3744 | 0.3769 | 0.70% | 3 |
| change_page_size | noop | 64 | 8192 | 0.3759 | 0.3769 | 0.28% | 3 |
| change_page_size | noop | 128 | 8192 | 0.3759 | 0.3770 | 0.38% | 3 |
| change_page_size | noop | 256 | 8192 | 0.3750 | 0.3787 | 0.80% | 3 |
| change_page_size | rel | 64 | 8192 | 0.3743 | 0.3796 | 1.41% | 3 |
| change_page_size | rel | 128 | 8192 | 0.3751 | 0.3803 | 1.47% | 3 |
| change_page_size | rel | 256 | 8192 | 0.3753 | 0.3801 | 1.20% | 3 |

### fig9_numeric: RMSE against a float64 reference

| variant | dtype | implementation | RMSE |
|---|---|---|---|
| noop | bfloat16 | flex | 8.268e-05 |
| noop | bfloat16 | sdpa_math | 6.109e-05 |
| noop | bfloat16 | sdpa_efficient | 8.256e-05 |
| noop | bfloat16 | sdpa_flash | 8.270e-05 |
| noop | bfloat16 | sdpa_cudnn | 8.289e-05 |
| noop | bfloat16 | flash_attn_pkg | 8.270e-05 |
| noop | float16 | flex | 1.033e-05 |
| noop | float16 | sdpa_math | 7.633e-06 |
| noop | float16 | sdpa_efficient | 1.032e-05 |
| noop | float16 | sdpa_flash | 1.034e-05 |
| noop | float16 | sdpa_cudnn | 1.036e-05 |
| noop | float16 | flash_attn_pkg | 1.034e-05 |
| causal | bfloat16 | flex | 1.870e-04 |
| causal | bfloat16 | sdpa_math | 1.482e-04 |
| causal | bfloat16 | sdpa_efficient | 1.865e-04 |
| causal | bfloat16 | sdpa_flash | 1.870e-04 |
| causal | bfloat16 | sdpa_cudnn | 1.878e-04 |
| causal | bfloat16 | flash_attn_pkg | 1.870e-04 |
| causal | float16 | flex | 2.330e-05 |
| causal | float16 | sdpa_math | 1.844e-05 |
| causal | float16 | sdpa_efficient | 2.325e-05 |
| causal | float16 | sdpa_flash | 2.330e-05 |
| causal | float16 | sdpa_cudnn | 2.340e-05 |
| causal | float16 | flash_attn_pkg | 2.330e-05 |

### Not measured (out of memory, unsupported by that baseline, or failed)

- alibi, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: efficient
- alibi, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: math
- alibi, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: math
- causal, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: efficient
- causal, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: math
- causal, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: math
- document_mask, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: cudnn
- document_mask, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: efficient
- document_mask, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: math
- document_mask, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: cudnn
- document_mask, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: efficient
- document_mask, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: math
- noop, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: efficient
- noop, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: math
- noop, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: math
- prefix_lm, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: efficient
- prefix_lm, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: fav2
- prefix_lm, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: math
- prefix_lm, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: fav2
- prefix_lm, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: math
- sliding_window, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: efficient
- sliding_window, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: math
- sliding_window, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: math
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: cudnn
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: efficient
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: math
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: cudnn
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: efficient
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: math
- causal, 1k, GQA (Hq=16, Hkv=2) [fig7_top]: efficient
- causal, 1k, GQA (Hq=16, Hkv=2) [fig7_top]: math
- causal, 4k, GQA (Hq=16, Hkv=2) [fig7_top]: efficient
- causal, 4k, GQA (Hq=16, Hkv=2) [fig7_top]: math
- causal, 16k, GQA (Hq=16, Hkv=2) [fig7_top]: efficient
- causal, 16k, GQA (Hq=16, Hkv=2) [fig7_top]: math
- causal, 64k, GQA (Hq=16, Hkv=2) [fig7_top]: efficient
- causal, 64k, GQA (Hq=16, Hkv=2) [fig7_top]: math
- causal, 16k, MHA (Hq=16, Hkv=16) [fig7_top]: math
- causal, 64k, MHA (Hq=16, Hkv=16) [fig7_top]: math
- alibi, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: cudnn
- alibi, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: efficient
- alibi, 16k, MHA (Hq=16, Hkv=16) [fig8_right]: cudnn
- causal, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: cudnn
- causal, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: efficient
- causal, 16k, MHA (Hq=16, Hkv=16) [fig8_right]: cudnn
- noop, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: cudnn
- noop, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: efficient
- noop, 16k, MHA (Hq=16, Hkv=16) [fig8_right]: cudnn
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: cudnn
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: efficient
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig8_right]: math
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig8_right]: cudnn
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig8_right]: efficient
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig8_right]: math
