# FlexAttention reproduction: results

Environment: `{"python": "3.12.3", "platform": "Linux-6.11.0-1016-nvidia-x86_64-with-glibc2.39", "torch": "2.8.0+cu128", "cuda_runtime": "12.8", "cudnn": 91002, "gpu": "NVIDIA H100 80GB HBM3", "gpu_count": 1, "gpu_memory_gb": 79.2, "triton": "3.4.0", "flash_attn": "2.8.3.post2", "flash_attn_3": "missing (ModuleNotFoundError)", "numpy": "2.5.5", "attn_gym": "0.0.4", "driver": "580.159.04, 700.00 W"}`

## Paper's claims next to this reproduction

| claim | paper | this reproduction |
|---|---|---|
| Causal mask, forward, FlexAttention vs FlashAttention-2 (1k-64k tokens) | 1.00x-1.22x | 1.02x-1.29x (8 configs) |
| Causal mask, backward, FlexAttention vs FlashAttention-2 (1k-64k tokens) | 0.86x-1.05x | 0.99x-1.07x (8 configs) |
| Variants FlashAttention-2 supports, forward and backward, 16k tokens | 0.68x-1.43x | 0.72x-1.46x (24 configs) |
| Causal mask (1k-64k tokens), forward, FlexAttention vs FlashAttention-3 | plotted, no range stated | 0.69x-0.83x (8 configs) |
| Causal mask (1k-64k tokens), backward, FlexAttention vs FlashAttention-3 | plotted, no range stated | 0.56x-0.82x (8 configs) |
| Variants FlashAttention-3 supports, 16k tokens, forward, FlexAttention vs FlashAttention-3 | plotted, no range stated | 0.40x-0.83x (10 configs) |
| Variants FlashAttention-3 supports, 16k tokens, backward, FlexAttention vs FlashAttention-3 | plotted, no range stated | 0.48x-0.75x (10 configs) |

## Measurements

### fig7_bottom: median over repeats

| config | flex fwd TFLOPS | cudnn fwd TFLOPS | fav2 fwd TFLOPS | flex bwd TFLOPS | cudnn bwd TFLOPS | fav2 bwd TFLOPS | fwd flex / cudnn | fwd flex / fav2 | bwd flex / cudnn | bwd flex / fav2 |
|---|---|---|---|---|---|---|---|---|---|---|
| alibi, 16k, MHA (Hq=16, Hkv=16) | 328.8 | 115.3 | 287.2 | 297.1 | 143.6 | 291.6 | 2.85x | 1.14x | 2.07x | 1.02x |
| causal, 16k, MHA (Hq=16, Hkv=16) | 407.8 | 568.4 | 326.0 | 323.5 | 444.5 | 304.2 | 0.72x | 1.25x | 0.73x | 1.06x |
| document_mask, 16k, MHA (Hq=16, Hkv=16) | 232.7 | n/a | 321.4 | 263.4 | n/a | 294.7 | n/a | 0.72x | n/a | 0.89x |
| noop, 16k, MHA (Hq=16, Hkv=16) | 417.0 | 579.5 | 346.1 | 334.2 | 484.5 | 316.5 | 0.72x | 1.20x | 0.69x | 1.06x |
| prefix_lm, 16k, MHA (Hq=16, Hkv=16) | 402.0 | 112.2 | n/a | 319.6 | 143.8 | n/a | 3.58x | n/a | 2.22x | n/a |
| sliding_window, 16k, MHA (Hq=16, Hkv=16) | 274.6 | 8.7 | 196.1 | 176.5 | 11.0 | 177.2 | 31.64x | 1.40x | 16.08x | 1.00x |
| softcap, 16k, MHA (Hq=16, Hkv=16) | 313.1 | n/a | 287.3 | 248.9 | n/a | 231.2 | n/a | 1.09x | n/a | 1.08x |
| alibi, 16k, GQA (Hq=16, Hkv=2) | 343.9 | 113.7 | 292.2 | 294.5 | 144.0 | 292.8 | 3.02x | 1.18x | 2.04x | 1.01x |
| causal, 16k, GQA (Hq=16, Hkv=2) | 418.6 | 546.9 | 333.9 | 320.2 | 437.5 | 304.9 | 0.77x | 1.25x | 0.73x | 1.05x |
| document_mask, 16k, GQA (Hq=16, Hkv=2) | 241.3 | n/a | 330.0 | 304.4 | n/a | 296.1 | n/a | 0.73x | n/a | 1.03x |
| noop, 16k, GQA (Hq=16, Hkv=2) | 424.1 | 563.9 | 350.8 | 329.1 | 478.8 | 317.3 | 0.75x | 1.21x | 0.69x | 1.04x |
| prefix_lm, 16k, GQA (Hq=16, Hkv=2) | 413.4 | 114.2 | n/a | 318.1 | 143.4 | n/a | 3.62x | n/a | 2.22x | n/a |
| sliding_window, 16k, GQA (Hq=16, Hkv=2) | 271.5 | 8.9 | 186.6 | 202.6 | 11.0 | 188.9 | 30.68x | 1.46x | 18.43x | 1.07x |
| softcap, 16k, GQA (Hq=16, Hkv=2) | 329.0 | n/a | 288.9 | 244.4 | n/a | 232.0 | n/a | 1.14x | n/a | 1.05x |

### fig7_bottom_fa3: median over repeats

| config | flex fwd TFLOPS | cudnn fwd TFLOPS | fav3 fwd TFLOPS | flex bwd TFLOPS | cudnn bwd TFLOPS | fav3 bwd TFLOPS | fwd flex / cudnn | fwd flex / fav3 | bwd flex / cudnn | bwd flex / fav3 |
|---|---|---|---|---|---|---|---|---|---|---|
| alibi, 16k, MHA (Hq=16, Hkv=16) | 305.9 | 115.3 | n/a | 304.8 | 143.7 | n/a | 2.65x | n/a | 2.12x | n/a |
| causal, 16k, MHA (Hq=16, Hkv=16) | 405.6 | 568.5 | 592.6 | 324.9 | 447.5 | 567.0 | 0.71x | 0.68x | 0.73x | 0.57x |
| document_mask, 16k, MHA (Hq=16, Hkv=16) | 230.0 | n/a | 574.2 | 267.3 | n/a | 552.6 | n/a | 0.40x | n/a | 0.48x |
| noop, 16k, MHA (Hq=16, Hkv=16) | 419.0 | 584.5 | 592.0 | 336.3 | 483.5 | 574.9 | 0.72x | 0.71x | 0.70x | 0.58x |
| prefix_lm, 16k, MHA (Hq=16, Hkv=16) | 399.3 | 111.9 | n/a | 325.1 | 143.8 | n/a | 3.57x | n/a | 2.26x | n/a |
| sliding_window, 16k, MHA (Hq=16, Hkv=16) | 269.7 | 8.6 | 347.6 | 178.7 | 11.0 | 261.1 | 31.32x | 0.78x | 16.28x | 0.68x |
| softcap, 16k, MHA (Hq=16, Hkv=16) | 309.3 | n/a | 392.6 | 252.6 | n/a | 447.0 | n/a | 0.79x | n/a | 0.57x |
| alibi, 16k, GQA (Hq=16, Hkv=2) | 321.0 | 114.7 | n/a | 304.0 | 143.9 | n/a | 2.80x | n/a | 2.11x | n/a |
| causal, 16k, GQA (Hq=16, Hkv=2) | 418.2 | 550.2 | 572.6 | 317.4 | 436.8 | 553.2 | 0.76x | 0.73x | 0.73x | 0.57x |
| document_mask, 16k, GQA (Hq=16, Hkv=2) | 236.9 | n/a | 544.5 | 304.8 | n/a | 550.7 | n/a | 0.44x | n/a | 0.55x |
| noop, 16k, GQA (Hq=16, Hkv=2) | 420.8 | 563.9 | 560.4 | 329.1 | 478.5 | 555.7 | 0.75x | 0.75x | 0.69x | 0.59x |
| prefix_lm, 16k, GQA (Hq=16, Hkv=2) | 411.0 | 114.3 | n/a | 319.1 | 143.3 | n/a | 3.60x | n/a | 2.23x | n/a |
| sliding_window, 16k, GQA (Hq=16, Hkv=2) | 275.4 | 8.9 | 354.1 | 205.9 | 11.0 | 275.9 | 31.08x | 0.78x | 18.66x | 0.75x |
| softcap, 16k, GQA (Hq=16, Hkv=2) | 323.1 | n/a | 389.3 | 248.2 | n/a | 436.0 | n/a | 0.83x | n/a | 0.57x |

### fig7_top: median over repeats

| config | flex fwd TFLOPS | cudnn fwd TFLOPS | fav2 fwd TFLOPS | flex bwd TFLOPS | cudnn bwd TFLOPS | fav2 bwd TFLOPS | fwd flex / cudnn | fwd flex / fav2 | bwd flex / cudnn | bwd flex / fav2 |
|---|---|---|---|---|---|---|---|---|---|---|
| causal, 1k, MHA (Hq=16, Hkv=16) | 288.0 | 372.2 | 281.0 | 176.7 | 209.6 | 178.2 | 0.77x | 1.02x | 0.84x | 0.99x |
| causal, 4k, MHA (Hq=16, Hkv=16) | 380.0 | 505.4 | 315.9 | 274.7 | 362.3 | 261.0 | 0.75x | 1.20x | 0.76x | 1.05x |
| causal, 16k, MHA (Hq=16, Hkv=16) | 408.0 | 568.2 | 328.2 | 322.9 | 445.5 | 304.1 | 0.72x | 1.24x | 0.72x | 1.06x |
| causal, 64k, MHA (Hq=16, Hkv=16) | 422.1 | 562.6 | 328.0 | 335.3 | 464.2 | 316.9 | 0.75x | 1.29x | 0.72x | 1.06x |
| causal, 1k, GQA (Hq=16, Hkv=2) | 300.7 | 383.1 | 290.7 | 206.5 | 230.2 | 195.3 | 0.78x | 1.03x | 0.90x | 1.06x |
| causal, 4k, GQA (Hq=16, Hkv=2) | 397.9 | 504.1 | 324.6 | 288.1 | 375.9 | 269.6 | 0.79x | 1.23x | 0.77x | 1.07x |
| causal, 16k, GQA (Hq=16, Hkv=2) | 419.8 | 553.3 | 334.0 | 322.7 | 439.4 | 305.4 | 0.76x | 1.26x | 0.73x | 1.06x |
| causal, 64k, GQA (Hq=16, Hkv=2) | 426.5 | 560.5 | 331.3 | 324.1 | 455.4 | 313.0 | 0.76x | 1.29x | 0.71x | 1.04x |

### fig7_top_fa3: median over repeats

| config | flex fwd TFLOPS | cudnn fwd TFLOPS | fav3 fwd TFLOPS | flex bwd TFLOPS | cudnn bwd TFLOPS | fav3 bwd TFLOPS | fwd flex / cudnn | fwd flex / fav3 | bwd flex / cudnn | bwd flex / fav3 |
|---|---|---|---|---|---|---|---|---|---|---|
| causal, 1k, MHA (Hq=16, Hkv=16) | 288.2 | 371.2 | 346.6 | 179.2 | 209.5 | 231.9 | 0.78x | 0.83x | 0.86x | 0.77x |
| causal, 4k, MHA (Hq=16, Hkv=16) | 374.7 | 510.4 | 527.1 | 274.4 | 360.1 | 446.0 | 0.73x | 0.71x | 0.76x | 0.62x |
| causal, 16k, MHA (Hq=16, Hkv=16) | 406.2 | 564.3 | 588.6 | 324.5 | 443.3 | 562.8 | 0.72x | 0.69x | 0.73x | 0.58x |
| causal, 64k, MHA (Hq=16, Hkv=16) | 424.9 | 570.5 | 590.7 | 343.6 | 466.2 | 591.8 | 0.74x | 0.72x | 0.74x | 0.58x |
| causal, 1k, GQA (Hq=16, Hkv=2) | 299.5 | 386.2 | 395.3 | 210.0 | 230.2 | 255.3 | 0.78x | 0.76x | 0.91x | 0.82x |
| causal, 4k, GQA (Hq=16, Hkv=2) | 394.0 | 504.5 | 518.7 | 287.6 | 377.3 | 463.4 | 0.78x | 0.76x | 0.76x | 0.62x |
| causal, 16k, GQA (Hq=16, Hkv=2) | 418.0 | 552.4 | 572.8 | 320.0 | 440.4 | 556.0 | 0.76x | 0.73x | 0.73x | 0.58x |
| causal, 64k, GQA (Hq=16, Hkv=2) | 427.3 | 561.6 | 580.7 | 319.4 | 457.9 | 570.7 | 0.76x | 0.74x | 0.70x | 0.56x |

### Control: the same test in both environments, time with PyTorch 2.9 / time with PyTorch 2.8

| config | flex fwd | flex bwd | cudnn fwd | cudnn bwd |
|---|---|---|---|---|
| alibi, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom] | 1.071 | 0.969 | 0.991 | 1.001 |
| alibi, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom] | 1.075 | 0.975 | 1.000 | 0.999 |
| causal, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom] | 1.001 | 1.009 | 0.994 | 1.002 |
| causal, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom] | 1.006 | 0.996 | 1.000 | 0.993 |
| document_mask, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom] | 1.019 | 0.999 | n/a | n/a |
| document_mask, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom] | 1.012 | 0.986 | n/a | n/a |
| noop, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom] | 1.008 | 1.000 | 1.000 | 1.001 |
| noop, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom] | 0.995 | 0.994 | 0.991 | 1.002 |
| prefix_lm, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom] | 1.006 | 0.997 | 0.999 | 1.001 |
| prefix_lm, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom] | 1.007 | 0.983 | 1.002 | 1.000 |
| sliding_window, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom] | 0.986 | 0.984 | 0.999 | 0.997 |
| sliding_window, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom] | 1.018 | 0.987 | 1.008 | 0.999 |
| softcap, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom] | 1.018 | 0.985 | n/a | n/a |
| softcap, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom] | 1.012 | 0.985 | n/a | n/a |
| causal, 1k, GQA (Hq=16, Hkv=2) [fig7_top] | 1.004 | 0.984 | 0.992 | 1.000 |
| causal, 4k, GQA (Hq=16, Hkv=2) [fig7_top] | 1.010 | 1.002 | 0.999 | 0.996 |
| causal, 16k, GQA (Hq=16, Hkv=2) [fig7_top] | 1.004 | 1.009 | 1.002 | 0.998 |
| causal, 64k, GQA (Hq=16, Hkv=2) [fig7_top] | 0.998 | 1.015 | 0.998 | 0.995 |
| causal, 1k, MHA (Hq=16, Hkv=16) [fig7_top] | 1.000 | 0.986 | 1.003 | 1.001 |
| causal, 4k, MHA (Hq=16, Hkv=16) [fig7_top] | 1.014 | 1.001 | 0.990 | 1.006 |
| causal, 16k, MHA (Hq=16, Hkv=16) [fig7_top] | 1.004 | 0.995 | 1.007 | 1.005 |
| causal, 64k, MHA (Hq=16, Hkv=16) [fig7_top] | 0.993 | 0.976 | 0.986 | 0.996 |

Run-to-run spread of FlexAttention forward time, (max - min) / median over repeats: median 0.3%, worst 1.8%.

### fig9_numeric: RMSE against a float64 reference

| variant | dtype | implementation | RMSE |
|---|---|---|---|
| noop | bfloat16 | flex | 8.268e-05 |
| noop | bfloat16 | sdpa_math | 6.109e-05 |
| noop | bfloat16 | sdpa_efficient | 8.256e-05 |
| noop | bfloat16 | sdpa_flash | 8.270e-05 |
| noop | bfloat16 | sdpa_cudnn | 8.289e-05 |
| noop | bfloat16 | flash_attn_3_pkg | 8.276e-05 |
| noop | float16 | flex | 1.033e-05 |
| noop | float16 | sdpa_math | 7.633e-06 |
| noop | float16 | sdpa_efficient | 1.032e-05 |
| noop | float16 | sdpa_flash | 1.034e-05 |
| noop | float16 | sdpa_cudnn | 1.036e-05 |
| noop | float16 | flash_attn_3_pkg | 1.034e-05 |
| causal | bfloat16 | flex | 1.870e-04 |
| causal | bfloat16 | sdpa_math | 1.482e-04 |
| causal | bfloat16 | sdpa_efficient | 1.865e-04 |
| causal | bfloat16 | sdpa_flash | 1.870e-04 |
| causal | bfloat16 | sdpa_cudnn | 1.878e-04 |
| causal | bfloat16 | flash_attn_3_pkg | 1.870e-04 |
| causal | float16 | flex | 2.330e-05 |
| causal | float16 | sdpa_math | 1.844e-05 |
| causal | float16 | sdpa_efficient | 2.325e-05 |
| causal | float16 | sdpa_flash | 2.330e-05 |
| causal | float16 | sdpa_cudnn | 2.340e-05 |
| causal | float16 | flash_attn_3_pkg | 2.330e-05 |

### Not measured (out of memory, unsupported by that baseline, or failed)

- document_mask, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: cudnn
- document_mask, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: cudnn
- prefix_lm, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: fav2
- prefix_lm, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: fav2
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom]: cudnn
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom]: cudnn
- alibi, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom_fa3]: fav3
- alibi, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom_fa3]: fav3
- document_mask, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom_fa3]: cudnn
- document_mask, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom_fa3]: cudnn
- prefix_lm, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom_fa3]: fav3
- prefix_lm, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom_fa3]: fav3
- softcap, 16k, GQA (Hq=16, Hkv=2) [fig7_bottom_fa3]: cudnn
- softcap, 16k, MHA (Hq=16, Hkv=16) [fig7_bottom_fa3]: cudnn
