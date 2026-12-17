# End-to-end: gpt-fast with SDPA and with FlexAttention

Medians of the measured samples of one process per row; the compilation pass is left out.
`decode` is the token-by-token loop only; `total` is gpt-fast's own number (new tokens divided by the time of prefill plus decoding).

## Llama-3.1-8B (GQA 32/8)

| context | SDPA decode tok/s | Flex decode tok/s | decode speedup | SDPA total tok/s | Flex total tok/s | total speedup | SDPA prefill s | Flex prefill s | peak memory GB (SDPA / Flex) | same first tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 169.3 | 168.3 | **0.99x** | 167.3 | 166.6 | 1.00x | 0.02 | 0.02 | 16.8 / 16.7 | 0 of 16 |
| 2048 | 162.2 | 166.9 | **1.03x** | 157.0 | 162.5 | 1.04x | 0.06 | 0.05 | 17.4 / 17.2 | 16 of 16 |
| 4096 | 156.7 | 164.9 | **1.05x** | 143.6 | 155.1 | 1.08x | 0.15 | 0.10 | 18.6 / 18.4 | 16 of 16 |
| 8192 | 145.8 | 160.3 | **1.10x** | 116.8 | 140.1 | 1.20x | 0.44 | 0.24 | 21.1 / 20.3 | 16 of 16 |
| 16384 | 122.3 | 151.1 | **1.24x** | 72.9 | 113.8 | 1.56x | 1.43 | 0.56 | 27.2 / 24.5 | 16 of 16 |

## Next to the paper

| | paper (Llama 3.1-8B, Fig. 11) | this run |
|---|---|---|
| Llama-3.1-8B, decoding loop, 1k to 16k | 1.22x to 2.04x | 0.99x to 1.24x |
| Llama-3.1-8B, gpt-fast's printed tokens/s, 1k to 16k | same | 1.00x to 1.56x |
| Llama-3.1-8B, at 16k context | 2.04x | 1.24x decoding, 1.56x printed |
