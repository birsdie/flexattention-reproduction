"""Runs one unmodified gpt-fast checkout once and reports how fast it generated.

AI-generated (Claude). gpt-fast itself is the authors' code and is not changed:
this file imports its generate.py, puts timers around two of its functions
(`generate` and `decode_n_tokens`) and calls its `main()` with the arguments its
command line would pass. One line starting with `@@E2E ` is printed per sample.

  total_s    whole `generate()` call: prefill of the prompt plus decoding
  decode_s   the token-by-token loop only (`decode_n_tokens`)
  prefill_s  total_s - decode_s

Usage (from anywhere):
  python gptfast_runner.py --gptfast_dir <checkout> --checkpoint_path <model.pth> \
      --prompt_tokens 16128 --max_new_tokens 256 --num_samples 5 --compile_prefill
"""

import argparse
import builtins
import json
import os
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gptfast_dir", required=True)
    parser.add_argument("--checkpoint_path", required=True)
    parser.add_argument("--prompt_tokens", type=int, default=768)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_samples", type=int, default=5)
    parser.add_argument("--compile_prefill", action="store_true")
    parser.add_argument("--no_compile", action="store_true")
    parser.add_argument("--device", default=None)
    # gpt-fast picks the model shape from the checkpoint folder's name. These two
    # change one entry of its table of shapes, for example a longer context.
    parser.add_argument("--config_name", default=None)
    parser.add_argument("--config_override", default="{}")
    # Writes a randomly initialised checkpoint and exits (for the quick check).
    parser.add_argument("--make_random_checkpoint", action="store_true")
    # Test only: compile with another backend (the laptop check uses "eager").
    parser.add_argument("--compile_backend", default=None)
    args = parser.parse_args()

    gptfast_dir = os.path.abspath(args.gptfast_dir)
    checkpoint_path = Path(os.path.abspath(args.checkpoint_path))
    sys.path.insert(0, gptfast_dir)
    os.chdir(gptfast_dir)

    import torch

    if args.compile_backend:
        real_compile = torch.compile

        def compile_with_backend(fn=None, **kwargs):
            kwargs.pop("mode", None)
            kwargs["backend"] = args.compile_backend
            return real_compile(fn, **kwargs)

        torch.compile = compile_with_backend

    import model as gptfast_model

    override = json.loads(args.config_override)
    if override:
        gptfast_model.transformer_configs[args.config_name].update(override)
        print(f"config {args.config_name} changed with {override}", flush=True)

    if args.make_random_checkpoint:
        torch.manual_seed(0)
        net = gptfast_model.Transformer.from_name(checkpoint_path.parent.name)
        for parameter in net.parameters():
            torch.nn.init.normal_(parameter, std=0.02)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(net.state_dict(), checkpoint_path)
        print(f"wrote a random checkpoint to {checkpoint_path}", flush=True)
        return

    import generate as gen

    device = args.device or gen.default_device
    compiled = not args.no_compile

    def sync():
        if "cuda" in device:
            torch.cuda.synchronize()

    state = {"calls": 0}

    original_decode = gen.decode_n_tokens

    def timed_decode(*a, **kw):
        sync()
        start = time.perf_counter()
        out = original_decode(*a, **kw)
        sync()
        state["decode_s"] = time.perf_counter() - start
        state["decode_tokens"] = int(a[3]) if len(a) > 3 else int(kw["num_new_tokens"])
        return out

    original_generate = gen.generate

    def timed_generate(net, prompt, max_new_tokens, *a, **kw):
        state.pop("decode_s", None)
        sync()
        start = time.perf_counter()
        seq, stats = original_generate(net, prompt, max_new_tokens, *a, **kw)
        sync()
        total = time.perf_counter() - start
        prompt_len = int(prompt.size(-1))
        decode_s = state.get("decode_s", float("nan"))
        sample = state["calls"] - (1 if compiled else 0)  # -1 is the compilation pass
        state["calls"] += 1
        print("@@E2E " + json.dumps({
            "sample": sample,
            "prompt_len": prompt_len,
            "new_tokens": int(max_new_tokens),
            "max_seq_length": int(net.max_seq_length),
            "total_s": total,
            "decode_s": decode_s,
            "prefill_s": total - decode_s,
            "decode_tokens": state.get("decode_tokens", 0),
            "first_tokens": [int(t) for t in seq[0, prompt_len:prompt_len + 16].tolist()],
        }), flush=True)
        return seq, stats

    def short_print(*values, **kw):
        # gpt-fast prints the whole generated text after every sample; with a
        # 16k-token prompt that is megabytes of log, so long strings are cut.
        values = [v if not isinstance(v, str) or len(v) <= 300 else v[:300] + f" ... [{len(v)} characters]"
                  for v in values]
        builtins.print(*values, **kw)
        sys.stdout.flush()

    gen.decode_n_tokens = timed_decode
    gen.generate = timed_generate
    gen.print = short_print

    torch.manual_seed(0)  # the same synthetic prompt for every implementation
    gen.main(
        prompt=args.prompt_tokens,
        interactive=False,
        num_samples=args.num_samples,
        max_new_tokens=args.max_new_tokens,
        batch_size=1,
        top_k=200,
        temperature=0.8,
        checkpoint_path=checkpoint_path,
        compile=compiled,
        compile_prefill=args.compile_prefill,
        profile=None,
        draft_checkpoint_path=None,
        speculate_k=5,
        device=device,
    )


if __name__ == "__main__":
    main()
