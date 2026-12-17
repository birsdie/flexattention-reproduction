"""End-to-end comparison in the shape of the paper's Fig. 11: tokens per second
of a whole 7B language model with standard attention (SDPA) and with
FlexAttention, at context lengths from 1k to 16k tokens.

AI-generated (Claude). The model code is the authors' gpt-fast, unmodified, at
two commits: the last one that calls `F.scaled_dot_product_attention` and the
merge commit that replaced that call with `flex_attention`. Every measurement
runs in its own process and is saved as soon as it exists, outside the run
directory, so a stopped run (the machine is a spot instance) continues where it
left off.
"""

import csv
import filecmp
import hashlib
import io
import json
import os
import re
import shutil
import ssl
import statistics
import subprocess
import sys
import tarfile
import threading
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PY = sys.executable

GPTFAST_URL = "https://codeload.github.com/meta-pytorch/gpt-fast/tar.gz/{sha}"
COMMITS = {
    # parent of the FlexAttention merge: F.scaled_dot_product_attention
    "sdpa": "32971d3129541c5bfb4f715abc33d1c5f408d204",
    # "flex-decoding-integrate" merge (same model.py and generate.py as today's main)
    "flex": "7dd5661e2adf2edd6a1042a2732dcd3a94064ad8",
}
IMPLS = ["sdpa", "flex"]

MODELS = [
    # Same layer shapes as Llama 3.1-8B (32 layers, width 4096, 32 query heads,
    # 8 key/value heads); only the vocabulary is smaller. Not gated.
    dict(key="mistral7b", name="Mistral-7B", repo="mistralai/Mistral-7B-v0.1",
         revision="27d67f1b5f57dc0953326b2601d68371d40ea8da", heads="GQA 32/8",
         config="Mistral-7B", override={"block_size": 16384}),
    # Multi-head attention (32 key/value heads); gpt-fast's own entry has a 16k context.
    dict(key="codellama7b", name="CodeLlama-7B", repo="codellama/CodeLlama-7b-Python-hf",
         revision="d4178f5d2eead875e627ec487b23679266319b7f", heads="MHA 32/32",
         config="CodeLlama-7b-Python-hf", override={}),
]
CONTEXTS = [1024, 2048, 4096, 8192, 16384]
MAX_NEW_TOKENS = 256
NUM_SAMPLES = 5
TIMEOUT_S = 40 * 60

FIELDS = ["model", "heads", "impl", "context", "prompt_len", "new_tokens", "sample",
          "total_s", "decode_s", "prefill_s", "decode_tok_s", "total_tok_s",
          "authors_tok_s", "compile_prefill", "compile_s", "peak_mem_gb",
          "first_tokens", "error"]


def report(fields):
    print("::orx:: " + json.dumps(fields), flush=True)


def stream(cmd, cwd=None, on_line=None, timeout=None) -> int:
    """Runs cmd, echoing its output line by line; returns its exit code."""
    env = dict(os.environ, PYTHONUNBUFFERED="1", HF_HUB_DISABLE_TELEMETRY="1")
    proc = subprocess.Popen(cmd, cwd=cwd, env=env, text=True, bufsize=1, errors="replace",
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    timer = None
    if timeout:
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            if on_line:
                on_line(line)
        return proc.wait()
    finally:
        if timer:
            timer.cancel()


def base_dir() -> str:
    base = os.environ.get("FLEXREPRO_STATE", os.path.expanduser("~/.cache/flexattn-repro"))
    path = os.path.join(base, "e2e")
    os.makedirs(path, exist_ok=True)
    return path


def results_dir(base) -> str:
    """Results are kept per version of the code that produces them."""
    digest = hashlib.sha256()
    for name in ("run_e2e.py", "gptfast_runner.py"):
        with open(os.path.join(HERE, name), "rb") as f:
            digest.update(f.read())
    path = os.path.join(base, "results-" + digest.hexdigest()[:12])
    os.makedirs(path, exist_ok=True)
    return path


def fetch_gptfast(base) -> dict:
    """Downloads the two gpt-fast commits and lists the files that differ."""
    dirs = {}
    for impl, sha in COMMITS.items():
        target = os.path.join(base, "gpt-fast", f"{impl}-{sha[:12]}")
        if not os.path.exists(os.path.join(target, ".ready")):
            shutil.rmtree(target, ignore_errors=True)
            os.makedirs(target)
            print(f"downloading gpt-fast {sha} ({impl})", flush=True)
            try:  # certificates of the packages when there are any, else the system's
                import certifi
                context = ssl.create_default_context(cafile=certifi.where())
            except ImportError:
                context = ssl.create_default_context()
            with urllib.request.urlopen(GPTFAST_URL.format(sha=sha), timeout=120, context=context) as response:
                data = response.read()
            with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
                for member in archive.getmembers():
                    # drop the archive's top folder
                    member.name = member.name.split("/", 1)[1] if "/" in member.name else ""
                    if member.name:
                        archive.extract(member, target, filter="data")
            open(os.path.join(target, ".ready"), "w").close()
        dirs[impl] = target

    def differing(a, b, prefix=""):
        cmp = filecmp.dircmp(a, b, ignore=[".ready", "__pycache__"])
        out = [prefix + n for n in cmp.diff_files + cmp.left_only + cmp.right_only]
        for sub in cmp.common_dirs:
            out += differing(os.path.join(a, sub), os.path.join(b, sub), prefix + sub + "/")
        return out

    print(f"files that differ between the two gpt-fast commits: {sorted(differing(dirs['sdpa'], dirs['flex']))}",
          flush=True)
    return dirs


def environment(out_path):
    code = r"""
import json, platform, subprocess, sys
import torch
info = {"python": sys.version.split()[0], "platform": platform.platform(),
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0), "gpu_count": torch.cuda.device_count(),
        "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)}
for name in ("triton", "sentencepiece", "safetensors", "huggingface_hub"):
    try:
        info[name] = __import__(name).__version__
    except Exception as error:
        info[name] = f"missing ({type(error).__name__})"
try:
    info["driver"] = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=driver_version,power.limit", "--format=csv,noheader"],
        text=True).strip().splitlines()[0]
except Exception as error:
    info["driver"] = f"unknown ({type(error).__name__})"
print(json.dumps(info, indent=2))
"""
    out = subprocess.run([PY, "-c", code], text=True, capture_output=True)
    print(out.stdout, out.stderr, flush=True)
    if out.returncode != 0:
        sys.exit("The environment check failed: PyTorch cannot use the GPU.")
    info = json.loads(out.stdout)
    info["gpt_fast_commits"] = COMMITS
    info["models"] = {m["name"]: f"{m['repo']}@{m['revision']}" for m in MODELS}
    with open(out_path, "w") as f:
        json.dump(info, f, indent=2)


def prepare_model(model, base, dirs) -> str:
    """Downloads the weights and converts them with gpt-fast's own script."""
    from huggingface_hub import snapshot_download

    ckpt_dir = os.path.join(base, "checkpoints", *model["repo"].split("/"))
    model_pth = os.path.join(ckpt_dir, "model.pth")
    if os.path.exists(os.path.join(ckpt_dir, ".converted")) and os.path.exists(model_pth):
        return model_pth
    print(f"downloading {model['repo']} at {model['revision']}", flush=True)
    snapshot_download(model["repo"], revision=model["revision"], local_dir=ckpt_dir,
                      allow_patterns=["*.safetensors", "model.safetensors.index.json",
                                      "tokenizer.model", "config.json"])
    code = stream([PY, os.path.join(dirs["flex"], "scripts", "convert_hf_checkpoint.py"),
                   "--checkpoint_dir", ckpt_dir], cwd=dirs["flex"])
    if code != 0 or not os.path.exists(model_pth):
        raise RuntimeError(f"converting {model['repo']} failed with exit code {code}")
    for name in os.listdir(ckpt_dir):
        if name.endswith(".safetensors"):
            os.remove(os.path.join(ckpt_dir, name))  # model.pth holds the same weights
    open(os.path.join(ckpt_dir, ".converted"), "w").close()
    return model_pth


COMPILE = re.compile(r"^Compilation time: ([\d.]+) seconds")
INFERENCE = re.compile(r"^Time for inference (\d+): ([\d.]+) sec total, ([\d.]+) tokens/sec")
MEMORY = re.compile(r"^Memory used: ([\d.]+) GB")


def run_once(gptfast_dir, checkpoint, prompt_tokens, new_tokens, samples, compile_prefill,
             config=None, override=None):
    """One gpt-fast process. Returns its exit code and what its output held."""
    cmd = [PY, os.path.join(HERE, "gptfast_runner.py"), "--gptfast_dir", gptfast_dir,
           "--checkpoint_path", checkpoint, "--prompt_tokens", str(prompt_tokens),
           "--max_new_tokens", str(new_tokens), "--num_samples", str(samples)]
    if compile_prefill:
        cmd.append("--compile_prefill")
    if override:
        cmd += ["--config_name", config, "--config_override", json.dumps(override)]
    found = {"samples": [], "authors": {}, "error": ""}

    def on_line(line):
        if line.startswith("@@E2E "):
            found["samples"].append(json.loads(line[len("@@E2E "):]))
            return
        match = COMPILE.match(line)
        if match:
            found["compile_s"] = float(match[1])
        match = INFERENCE.match(line)
        if match:
            found["authors"][int(match[1]) - 1] = float(match[3])
        match = MEMORY.match(line)
        if match:
            found["peak_mem_gb"] = float(match[1])
        if "Error" in line or "error:" in line:
            found["error"] = line.strip()[:300]

    code = stream(cmd, on_line=on_line, timeout=TIMEOUT_S)
    return code, found


def measure(model, impl, context, gptfast_dir, checkpoint):
    """Rows for one model, implementation and context length."""
    prompt_tokens = context - MAX_NEW_TOKENS
    base_row = {"model": model["name"], "heads": model["heads"], "impl": impl, "context": context,
                "prompt_len": prompt_tokens, "new_tokens": MAX_NEW_TOKENS}
    errors = []
    # gpt-fast's --compile_prefill first; without it, FlexAttention's prefill is
    # not compiled and falls back to a dense implementation that needs far more memory.
    for compile_prefill in (True, False):
        print(f"\n=== {model['name']} | {impl} | context {context} | prompt {prompt_tokens} + "
              f"{MAX_NEW_TOKENS} new | compile_prefill={compile_prefill}", flush=True)
        code, found = run_once(gptfast_dir, checkpoint, prompt_tokens, MAX_NEW_TOKENS, NUM_SAMPLES,
                               compile_prefill, model["config"], model["override"])
        measured = [s for s in found["samples"] if s["sample"] >= 0]
        if code == 0 and len(measured) == NUM_SAMPLES:
            rows = []
            for s in found["samples"]:
                rows.append(dict(
                    base_row, sample=s["sample"], total_s=s["total_s"], decode_s=s["decode_s"],
                    prefill_s=s["prefill_s"], decode_tok_s=s["decode_tokens"] / s["decode_s"],
                    total_tok_s=s["new_tokens"] / s["total_s"],
                    authors_tok_s=found["authors"].get(s["sample"], ""),
                    compile_prefill=int(compile_prefill), compile_s=found.get("compile_s", ""),
                    peak_mem_gb=found.get("peak_mem_gb", ""),
                    first_tokens=" ".join(str(t) for t in s["first_tokens"]), error=""))
            return rows
        reason = f"exit code {code}, {len(measured)} of {NUM_SAMPLES} samples; {found['error']}"
        print(f"[FAILED] {model['name']} {impl} {context} compile_prefill={compile_prefill}: {reason}",
              flush=True)
        errors.append(f"compile_prefill={compile_prefill}: {reason}")
    return [dict(base_row, sample="", error=" | ".join(errors))]


def median(rows, field):
    values = [float(r[field]) for r in rows if r["error"] == "" and int(r["sample"]) >= 0]
    return statistics.median(values) if values else float("nan")


def smoke(base, dirs):
    """Two minutes with a tiny random model, to find a broken setup before the downloads."""
    from huggingface_hub import hf_hub_download

    report({"phase": "smoke", "step": 0, "of": len(IMPLS), "unit": "runs"})
    ckpt_dir = os.path.join(base, "checkpoints", "smoke", "stories15M-gqa")
    os.makedirs(ckpt_dir, exist_ok=True)
    # gpt-fast needs a tokenizer file beside every checkpoint
    hf_hub_download(MODELS[0]["repo"], "tokenizer.model", revision=MODELS[0]["revision"], local_dir=ckpt_dir)
    checkpoint = os.path.join(ckpt_dir, "model.pth")
    override = {"n_local_heads": 2}
    subprocess.run([PY, os.path.join(HERE, "gptfast_runner.py"), "--gptfast_dir", dirs["flex"],
                    "--checkpoint_path", checkpoint, "--config_name", "stories15M",
                    "--config_override", json.dumps(override), "--make_random_checkpoint"], check=True)
    for index, impl in enumerate(IMPLS, 1):
        print(f"\n=== smoke | {impl}", flush=True)
        code, found = run_once(dirs[impl], checkpoint, 448, 64, 2, True, "stories15M", override)
        measured = [s for s in found["samples"] if s["sample"] >= 0]
        if code == 0 and len(measured) == 2:
            rate = statistics.median(s["decode_tokens"] / s["decode_s"] for s in measured)
            print(f"[SMOKE OK] {impl}: {rate:.0f} tokens/s on the tiny model", flush=True)
        else:
            print(f"[SMOKE FAILED] {impl}: exit code {code}; {found['error']}", flush=True)
        report({"step": index})


def main():
    base = base_dir()
    results = results_dir(base)
    print(f"sources and checkpoints are kept in {base}\nresults are kept in {results}", flush=True)
    e2e_csv = os.path.join(results, "e2e.csv")

    report({"phase": "fetch"})
    environment(os.path.join(results, "env_e2e.json"))
    dirs = fetch_gptfast(base)

    smoke(base, dirs)

    done = {}
    if os.path.exists(e2e_csv):
        with open(e2e_csv, newline="") as f:
            for row in csv.DictReader(f):
                done.setdefault((row["model"], row["impl"], int(row["context"])), []).append(row)

    complete_pairs = 0
    for model in MODELS:
        total = len(CONTEXTS) * len(IMPLS)
        wanted = [(model["name"], impl, c) for c in CONTEXTS for impl in IMPLS]
        need_model = any(key not in done or done[key][0]["error"] for key in wanted)
        checkpoint = None
        if need_model:
            report({"phase": f"download_{model['key']}"})
            try:
                checkpoint = prepare_model(model, base, dirs)
            except Exception as error:  # the other model can still be measured
                print(f"[FAILED] preparing {model['name']}: {type(error).__name__}: {error}", flush=True)
        report({"phase": model["key"], "step": 0, "of": total, "unit": "runs"})
        step = 0
        for context in CONTEXTS:
            for impl in IMPLS:
                key = (model["name"], impl, context)
                if key in done and not done[key][0]["error"]:
                    print(f"resumed {key}", flush=True)
                elif checkpoint:
                    rows = measure(model, impl, context, dirs[impl], checkpoint)
                    if not rows[0]["error"]:  # failures are tried again by the next run
                        new_file = not os.path.exists(e2e_csv)
                        with open(e2e_csv, "a", newline="") as f:
                            writer = csv.DictWriter(f, fieldnames=FIELDS)
                            if new_file:
                                writer.writeheader()
                            writer.writerows(rows)
                    done[key] = rows
                step += 1
                report({"step": step})
            pair = [done.get((model["name"], impl, context)) for impl in IMPLS]
            if all(p and not p[0]["error"] for p in pair):
                complete_pairs += 1
                sdpa, flex = pair
                report({"row": "e2e", "m": {
                    "config": f"{model['name']} {context // 1024}k",
                    "model": model["name"], "context": context,
                    "sdpa_tok_s": median(sdpa, "decode_tok_s"),
                    "flex_tok_s": median(flex, "decode_tok_s"),
                    "speedup": median(flex, "decode_tok_s") / median(sdpa, "decode_tok_s"),
                    "total_speedup": median(flex, "total_tok_s") / median(sdpa, "total_tok_s"),
                }})
                report({"m": {"decode_speedup": median(flex, "decode_tok_s") / median(sdpa, "decode_tok_s")}})

    report({"phase": "summary"})
    out = os.path.join(ROOT, "results")
    os.makedirs(out, exist_ok=True)
    # failures are not in e2e.csv; they go into their own file for the write-up
    failures = [rows[0] for rows in done.values() if rows[0]["error"]]
    with open(os.path.join(results, "e2e_failures.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(failures)
    for name in ("e2e.csv", "e2e_failures.csv", "env_e2e.json"):
        if os.path.exists(os.path.join(results, name)):
            shutil.copy(os.path.join(results, name), os.path.join(out, name))
    code = stream([PY, os.path.join(HERE, "summarize_e2e.py"), "--results", out, "--dump"])
    if complete_pairs == 0:
        sys.exit("No context length was measured with both implementations.")
    sys.exit(code)


if __name__ == "__main__":
    main()
