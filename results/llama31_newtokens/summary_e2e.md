# End-to-end: printed speedup by number of generated tokens

gpt-fast with SDPA and with FlexAttention at a fixed context; the prompt fills the context up to the generated tokens. Medians of the measured samples of one process per row.
`printed` is gpt-fast's own tokens/s (new tokens divided by the time of prefill plus decoding); `predicted` is what the earlier run's prefill time and decoding speed (16k context, 256 new tokens) give for that number of new tokens.

## Llama-3.1-8B (GQA 32/8)

| context | new tokens | SDPA printed tok/s | Flex printed tok/s | printed speedup | predicted | SDPA prefill s | Flex prefill s | SDPA decode tok/s | Flex decode tok/s | decode speedup |
|---|---|---|---|---|---|---|---|---|---|---|
| 16384 | 64 | 32.8 | 64.5 | **1.97x** | 1.99x | 1.43 | 0.57 | 120.9 | 150.2 | 1.24x |
| 16384 | 128 | 51.8 | 90.8 | **1.75x** | 1.76x | 1.43 | 0.57 | 121.6 | 150.8 | 1.24x |
| 16384 | 256 | 73.1 | 113.4 | **1.55x** | 1.56x | 1.42 | 0.56 | 122.4 | 150.1 | 1.23x |
| 16384 | 1024 | 106.1 | 139.8 | **1.32x** | 1.34x | 1.35 | 0.53 | 123.2 | 150.5 | 1.22x |
