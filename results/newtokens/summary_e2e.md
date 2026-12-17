# End-to-end: printed speedup by number of generated tokens

gpt-fast with SDPA and with FlexAttention at a fixed context; the prompt fills the context up to the generated tokens. Medians of the measured samples of one process per row.
`printed` is gpt-fast's own tokens/s (new tokens divided by the time of prefill plus decoding); `predicted` is what the earlier run's prefill time and decoding speed (16k context, 256 new tokens) give for that number of new tokens.

## Mistral-7B (GQA 32/8)

| context | new tokens | SDPA printed tok/s | Flex printed tok/s | printed speedup | predicted | SDPA prefill s | Flex prefill s | SDPA decode tok/s | Flex decode tok/s | decode speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | 64 | 33.6 | 67.2 | **2.00x** | 2.02x | 1.40 | 0.55 | 126.5 | 157.9 | 1.25x |
| 16384 | 128 | 53.1 | 94.9 | **1.79x** | 1.79x | 1.41 | 0.55 | 126.8 | 158.6 | 1.25x |
| 16384 | 256 | 75.1 | 119.4 | **1.59x** | 1.58x | 1.40 | 0.54 | 126.8 | 158.9 | 1.25x |
| 16384 | 1024 | 109.2 | 147.8 | **1.35x** | 1.35x | 1.34 | 0.51 | 127.2 | 159.4 | 1.25x |
