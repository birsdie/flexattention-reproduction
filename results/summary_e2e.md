# End-to-end: gpt-fast with SDPA and with FlexAttention

Medians of the measured samples of one process per row; the compilation pass is left out.
`decode` is the token-by-token loop only; `total` is gpt-fast's own number (new tokens divided by the time of prefill plus decoding).

## Mistral-7B (GQA 32/8)

| context | SDPA decode tok/s | Flex decode tok/s | decode speedup | SDPA total tok/s | Flex total tok/s | total speedup | SDPA prefill s | Flex prefill s | peak memory GB (SDPA / Flex) | same first tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 179.7 | 178.3 | **0.99x** | 177.6 | 176.5 | 0.99x | 0.02 | 0.02 | 14.9 / 14.9 | 16 of 16 |
| 2048 | 171.8 | 177.9 | **1.04x** | 166.2 | 173.2 | 1.04x | 0.06 | 0.04 | 15.3 / 15.2 | 7 of 16 |
| 4096 | 166.8 | 174.0 | **1.04x** | 152.6 | 163.8 | 1.07x | 0.15 | 0.10 | 16.2 / 16.1 | 16 of 16 |
| 8192 | 152.6 | 168.5 | **1.10x** | 121.9 | 147.5 | 1.21x | 0.43 | 0.22 | 17.9 / 17.2 | 16 of 16 |
| 16384 | 127.7 | 158.9 | **1.24x** | 75.4 | 119.5 | 1.59x | 1.40 | 0.54 | 22.4 / 19.8 | 16 of 16 |

## CodeLlama-7B (MHA 32/32)

| context | SDPA decode tok/s | Flex decode tok/s | decode speedup | SDPA total tok/s | Flex total tok/s | total speedup | SDPA prefill s | Flex prefill s | peak memory GB (SDPA / Flex) | same first tokens |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 184.4 | 183.5 | **1.00x** | 182.4 | 181.7 | 1.00x | 0.02 | 0.02 | 14.4 / 14.4 | 16 of 16 |
| 2048 | 177.6 | 177.5 | **1.00x** | 171.8 | 173.0 | 1.01x | 0.05 | 0.04 | 15.1 / 15.1 | 16 of 16 |
| 4096 | 164.9 | 167.2 | **1.01x** | 151.6 | 158.5 | 1.05x | 0.14 | 0.09 | 16.6 / 16.6 | 16 of 16 |
| 8192 | 147.7 | 150.7 | **1.02x** | 119.5 | 60.4 | 0.51x (*) | 0.42 | 2.55 | 20.0 / 48.1 | 0 of 16 |
| 16384 | 116.8 | 124.8 | **1.07x** | 72.2 | 100.2 | 1.39x | 1.37 | 0.51 | 27.5 / 25.3 | 16 of 16 |

(*) one of the two ran without `--compile_prefill`, so its prefill time, and with it the total, is not like for like; the decode columns are not affected.

## Next to the paper

| | paper (Llama 3.1-8B, Fig. 11) | this run |
|---|---|---|
| Mistral-7B, decoding loop, 1k to 16k | 1.22x to 2.04x | 0.99x to 1.24x |
| Mistral-7B, gpt-fast's printed tokens/s, 1k to 16k | same | 0.99x to 1.59x |
| Mistral-7B, at 16k context | 2.04x | 1.24x decoding, 1.59x printed |
| CodeLlama-7B, decoding loop, 1k to 16k | 1.22x to 2.04x | 1.00x to 1.07x |
| CodeLlama-7B, gpt-fast's printed tokens/s, 1k to 16k | same | 0.51x to 1.39x |
| CodeLlama-7B, at 16k context | 2.04x | 1.07x decoding, 1.39x printed |
