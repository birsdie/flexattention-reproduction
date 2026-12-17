"""Fig. 9: error of 16-bit attention outputs against a float64 reference.

AI-generated (Claude); the paper publishes no script for this figure. Each
implementation gets the same 16-bit inputs; the reference is PyTorch's unfused
("math") attention on those inputs promoted to float64. RMSE = sqrt(mean(diff^2)).
"""

import argparse
import csv

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

B, H, S, D = 2, 16, 2048, 64


def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    try:
        import flash_attn_3  # noqa: F401
        from flash_attn_interface import flash_attn_func
    except Exception as error:
        print(f"WARNING: flash_attn_3 is not usable ({error}); its row is left out")
        flash_attn_func = None

    flex = torch.compile(flex_attention)
    block_mask = create_block_mask(causal_mask, 1, 1, S, S, device="cuda")
    rows = []
    for attn_type in ("noop", "causal"):
        is_causal = attn_type == "causal"
        for dtype_name in ("bfloat16", "float16"):
            dtype = getattr(torch, dtype_name)
            torch.manual_seed(0)
            q, k, v = (torch.randn(B, H, S, D, device="cuda").to(dtype) for _ in range(3))
            with sdpa_kernel(SDPBackend.MATH):
                reference = F.scaled_dot_product_attention(
                    q.double(), k.double(), v.double(), is_causal=is_causal
                )

            def sdpa(backend):
                with sdpa_kernel(backend):
                    return F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)

            implementations = {
                "flex": lambda: flex(q, k, v, block_mask=block_mask if is_causal else None),
                "sdpa_math": lambda: sdpa(SDPBackend.MATH),
                "sdpa_efficient": lambda: sdpa(SDPBackend.EFFICIENT_ATTENTION),
                "sdpa_flash": lambda: sdpa(SDPBackend.FLASH_ATTENTION),
                "sdpa_cudnn": lambda: sdpa(SDPBackend.CUDNN_ATTENTION),
            }
            if flash_attn_func is not None:
                implementations["flash_attn_3_pkg"] = lambda: flash_attn_func(
                    q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), causal=is_causal
                ).transpose(1, 2)

            for name, run in implementations.items():
                try:
                    with torch.no_grad():
                        out = run()
                    rmse = (out.double() - reference).pow(2).mean().sqrt().item()
                    error = ""
                except Exception as exc:
                    rmse, error = float("nan"), f"{type(exc).__name__}: {str(exc)[:120]}"
                rows.append(dict(attn_type=attn_type, dtype=dtype_name, implementation=name,
                                 rmse=rmse, error=error))
                print(f"{attn_type:7s} {dtype_name:9s} {name:15s} rmse={rmse:.3e} {error}", flush=True)

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
