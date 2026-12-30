#!/usr/bin/env python3
"""Export TZF3 variants (f32, 1P-SPQT, 2P-Phoenix-2) and evaluate exact WER/CER via tinyasr-pq-bench."""
import json
import os
import re
import struct
import subprocess
import time
from pathlib import Path

import numpy as np
import safetensors.torch as st
import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "upstream/hf-tinyasr/checkpoints/float32/en-es-it-pt"
EVAL_DIR = ROOT / "eval_data"
VAR_DIR = EVAL_DIR / "variants"
VAR_DIR.mkdir(parents=True, exist_ok=True)
BENCH_BIN = Path(os.environ.get("CARGO_TARGET_DIR", str(ROOT / "target"))) / "release/tinyasr-pq-bench"

SKIP = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder", ".bypass_scale_unused")


def lloyd_max_ternary_group(w_flat: torch.Tensor, g: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 2-step Lloyd-Max balanced-ternary quantizer matching pqtrn-core::spqt."""
    n = w_flat.numel()
    pad = (-n) % g
    w = torch.nn.functional.pad(w_flat, (0, pad)) if pad else w_flat
    w = w.view(-1, g)
    mean_abs = w.abs().mean(dim=1, keepdim=True)
    tau = mean_abs * 0.68
    alpha = mean_abs.clone()
    for _ in range(2):
        mask = w.abs() > tau
        cnt = mask.sum(dim=1, keepdim=True)
        act_sum = (w.abs() * mask).sum(dim=1, keepdim=True)
        alpha = torch.where(cnt > 0, act_sum / cnt.clamp_min(1), mean_abs)
        tau = alpha * 0.5
    trits = torch.where(w.abs() > tau, torch.sign(w), torch.zeros_like(w))
    recon = (trits * alpha).view(-1)[:n]
    return trits.view(-1)[:n].to(torch.int8), alpha.view(-1), recon


def quant_spqt_recon(w: torch.Tensor, planes: int, g: int, q24_round: bool = True) -> torch.Tensor:
    """Quantize tensor to 1-plane or 2-plane residual SPQT and reconstruct float32."""
    orig_shape = w.shape
    res = w.float().reshape(-1)
    recon_total = torch.zeros_like(res)
    for _ in range(planes):
        t, alpha, _ = lloyd_max_ternary_group(res, g)
        if q24_round:
            # Quantize alpha to Q24 integer scale (matching PQTA01 wire representation!)
            q24 = torch.round(alpha * (1 << 24)).clamp(-2147483647, 2147483647)
            alpha_q = q24 / float(1 << 24)
        else:
            alpha_q = alpha
        pad = (-res.numel()) % g
        t_p = torch.nn.functional.pad(t.float(), (0, pad)).view(-1, g)
        r_p = (t_p * alpha_q.view(-1, 1)).view(-1)[:res.numel()]
        recon_total += r_p
        res = res - r_p
    return recon_total.reshape(orig_shape).cpu()


def quant_int8_per_row(w: torch.Tensor):
    x = w.reshape(w.shape[0], -1).float()
    s = (x.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12)
    c = (x / s).round().clamp(-127, 127).to(torch.int8)
    return c, s.reshape(w.shape[0], 1)


def is_enc_linear(k: str, v: torch.Tensor) -> bool:
    return v.dim() >= 2 and not k.endswith(".pos") and (
        "feed_forward" in k or "conv_module" in k or "nonlin_attention" in k or "self_attn" in k
    )


def export_tzf3(out_path: Path, sd: dict[str, torch.Tensor], cfg_json: dict, tokens: list[str], mode: str):
    cfg = cfg_json["runtime_config"]
    text = cfg_json["text_config"]
    with open(out_path, "wb") as f:
        f.write(b"TZF3")
        f.write(struct.pack("<I", len(cfg)))
        for k, v in cfg.items():
            b = k.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<i", int(v)))
        f.write(struct.pack("<I", len(text)))
        for k, v in text.items():
            b, t = k.encode(), v.encode()
            f.write(struct.pack("<H", len(b)) + b + struct.pack("<H", len(t)) + t)
        f.write(struct.pack("<I", len(sd)))
        for k, v in sd.items():
            b = k.encode()
            use_int8 = (
                mode.endswith("_enc")
                and v.dim() >= 2
                and not k.endswith(".pos")
                and not is_enc_linear(k, v)
            )
            if use_int8:
                codes, scales = quant_int8_per_row(v)
                f.write(struct.pack("<H", len(b)) + b + struct.pack("<BB", 1, v.dim()))
                f.write(struct.pack(f"<{v.dim()}I", *v.shape))
                row_k = int(np.prod(v.shape[1:]))
                f.write(struct.pack("<BIB", 8, row_k, 0))
                f.write(b"\0" * (-f.tell() % 4))
                f.write(codes.numpy().astype("int8").tobytes())
                f.write(b"\0" * (-f.tell() % 4))
                f.write(scales.numpy().astype("float32").tobytes())
            else:
                f.write(struct.pack("<H", len(b)) + b + struct.pack("<BB", 0, v.dim()))
                f.write(struct.pack(f"<{v.dim()}I", *v.shape))
                f.write(b"\0" * (-f.tell() % 4))
                f.write(v.float().contiguous().cpu().numpy().tobytes())
        f.write(struct.pack("<I", len(tokens)))
        for p in tokens:
            b = p.encode()
            f.write(struct.pack("<H", len(b)) + b)


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def edit_distance(a: list, b: list) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[m]


def eval_jsonl(jsonl_path: Path, refs: dict[str, str]):
    tot_w, err_w = 0, 0
    tot_c, err_c = 0, 0
    tot_dur, tot_dec = 0.0, 0.0
    for line in jsonl_path.read_text().splitlines():
        row = json.loads(line)
        key = Path(row["wav"]).name
        ref = normalize_text(refs[key])
        hyp = normalize_text(row["text"])
        rw, hw = ref.split(), hyp.split()
        tot_w += len(rw)
        err_w += edit_distance(rw, hw)
        tot_c += len(ref)
        err_c += edit_distance(list(ref), list(hyp))
        tot_dur += row["dur_s"]
        tot_dec += row["decode_ms"] / 1000.0
    return {
        "wer_pct": 100.0 * err_w / max(1, tot_w),
        "cer_pct": 100.0 * err_c / max(1, tot_c),
        "err_words": err_w,
        "total_words": tot_w,
        "rtf": tot_dec / max(1e-6, tot_dur),
        "decode_s": tot_dec,
        "audio_s": tot_dur,
    }


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cfg_json = json.loads((CKPT_DIR / "config.json").read_text())
    tokens = json.loads((CKPT_DIR / "tokens.json").read_text())
    sd_raw = st.load_file(str(CKPT_DIR / "model.safetensors"))
    eou_raw = st.load_file(str(CKPT_DIR / "eou_head.dequantized.safetensors"))
    base_sd = {k: v.float().contiguous() for k, v in sd_raw.items() if not k.startswith(SKIP)}
    for k, v in eou_raw.items():
        base_sd[k] = v.float().contiguous()

    manifest = json.loads((EVAL_DIR / "librispeech/manifest.json").read_text())
    refs = {Path(x["wav"]).name: x["text"] for x in manifest}

    variants = [
        ("f32_baseline", None, 0),
        ("spqt_1p_g64_all", 1, 64),
        ("spqt_1p_g64_enc", 1, 64),
        ("phoenix_2p_g64_all", 2, 64),
        ("phoenix_2p_g64_enc", 2, 64),
        ("phoenix_2p_g128_all", 2, 128),
    ]

    results = {}
    # Also evaluate upstream int4 already run or run now
    int4_jsonl = EVAL_DIR / "baseline_int4_results.jsonl"
    results["int4_upstream"] = eval_jsonl(int4_jsonl, refs)
    print("int4_upstream:", results["int4_upstream"])

    for name, planes, g in variants:
        t0 = time.time()
        sd_var = {}
        for k, v in base_sd.items():
            if planes is None:
                sd_var[k] = v
            elif name.endswith("_enc"):
                if is_enc_linear(k, v):
                    sd_var[k] = quant_spqt_recon(v.to(device), planes, g)
                else:
                    sd_var[k] = v
            else:
                if v.dim() >= 2 and not k.endswith(".pos"):
                    sd_var[k] = quant_spqt_recon(v.to(device), planes, g)
                else:
                    sd_var[k] = v
        tzf_path = VAR_DIR / f"{name}.tzf"
        export_tzf3(tzf_path, sd_var, cfg_json, tokens, name)
        out_jsonl = VAR_DIR / f"{name}_results.jsonl"
        subprocess.run(
            [
                str(BENCH_BIN),
                "list",
                str(tzf_path),
                str(EVAL_DIR / "silero_vad.onnx"),
                "en",
                "4",
                "8",
                str(EVAL_DIR / "librispeech_list.txt"),
                str(out_jsonl),
            ],
            cwd=str(ROOT),
            check=True,
        )
        m = eval_jsonl(out_jsonl, refs)
        m["prep_s"] = round(time.time() - t0, 2)
        results[name] = m
        print(f"{name:24s}: WER={m['wer_pct']:6.2f}% CER={m['cer_pct']:6.2f}% RTF={m['rtf']:.4f}")
        # Clean up large temporary f32 TZF to keep disk tidy
        tzf_path.unlink(missing_ok=True)

    (EVAL_DIR / "wer_sweep_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
