#!/usr/bin/env python3
"""Test improved zero-shot 1P-SPQT (norm-matched / g=32) and joint-LS 2P-Phoenix-2 + layer ablation."""
import json
import os
import subprocess
from pathlib import Path
import safetensors.torch as st
import torch

from quantize_and_eval import (
    BENCH_BIN,
    CKPT_DIR,
    EVAL_DIR,
    ROOT,
    SKIP,
    VAR_DIR,
    eval_jsonl,
    export_tzf3,
    is_enc_linear,
    lloyd_max_ternary_group,
)


def spqt_1p_norm_matched(w: torch.Tensor, g: int) -> torch.Tensor:
    """1-plane Lloyd-Max trits with variance-preserving least-squares scale + Frobenius match."""
    orig = w.shape
    wf = w.float().reshape(-1)
    n = wf.numel()
    t, alpha, recon = lloyd_max_ternary_group(wf, g)
    # Match total Frobenius norm per row or per group so activations don't exponentially decay
    pad = (-n) % g
    wp = torch.nn.functional.pad(wf, (0, pad)).view(-1, g)
    tp = torch.nn.functional.pad(t.float(), (0, pad)).view(-1, g)
    wn = wp.norm(dim=1, keepdim=True)
    tn = tp.norm(dim=1, keepdim=True).clamp_min(1e-12)
    alpha_fm = torch.where(tp.abs().sum(dim=1, keepdim=True) > 0, wn / tn, alpha.view(-1, 1))
    q24 = torch.round(alpha_fm * (1 << 24)).clamp(-2147483647, 2147483647)
    r = (tp * (q24 / float(1 << 24))).view(-1)[:n]
    return r.reshape(orig).cpu()


def phoenix_2p_joint_ls(w: torch.Tensor, g: int, iters: int = 3) -> torch.Tensor:
    """2-plane residual ternary with joint 2x2 least-squares scale refinement."""
    orig = w.shape
    wf = w.float().reshape(-1)
    n = wf.numel()
    pad = (-n) % g
    wp = torch.nn.functional.pad(wf, (0, pad)).view(-1, g)

    t0, a0, r0 = lloyd_max_ternary_group(wf, g)
    res = wf - r0
    t1, a1, _ = lloyd_max_ternary_group(res, g)
    T0 = torch.nn.functional.pad(t0.float(), (0, pad)).view(-1, g)
    T1 = torch.nn.functional.pad(t1.float(), (0, pad)).view(-1, g)

    # Coordinate refinement of T0, T1 and joint 2x2 LS solve for (s0, s1)
    s0 = a0.view(-1, 1)
    s1 = a1.view(-1, 1)
    for _ in range(iters):
        # Solve 2x2 normal eq per group: [T0.T0, T0.T1; T0.T1, T1.T1] [s0; s1] = [T0.W; T1.W]
        g00 = (T0 * T0).sum(dim=1, keepdim=True) + 1e-8
        g11 = (T1 * T1).sum(dim=1, keepdim=True) + 1e-8
        g01 = (T0 * T1).sum(dim=1, keepdim=True)
        b0 = (T0 * wp).sum(dim=1, keepdim=True)
        b1 = (T1 * wp).sum(dim=1, keepdim=True)
        det = (g00 * g11 - g01 * g01).clamp_min(1e-8)
        s0 = ((g11 * b0 - g01 * b1) / det).clamp(min=0.0)
        s1 = ((-g01 * b0 + g00 * b1) / det).clamp(min=0.0)
        # Re-choose T0 given s1*T1 and T1 given s0*T0
        r_for_0 = wp - s1 * T1
        T0 = torch.where(r_for_0.abs() > (s0 * 0.5), torch.sign(r_for_0), torch.zeros_like(T0))
        r_for_1 = wp - s0 * T0
        T1 = torch.where(r_for_1.abs() > (s1 * 0.5), torch.sign(r_for_1), torch.zeros_like(T1))

    # Final Q24 quantized scales
    g00 = (T0 * T0).sum(dim=1, keepdim=True) + 1e-8
    g11 = (T1 * T1).sum(dim=1, keepdim=True) + 1e-8
    g01 = (T0 * T1).sum(dim=1, keepdim=True)
    b0 = (T0 * wp).sum(dim=1, keepdim=True)
    b1 = (T1 * wp).sum(dim=1, keepdim=True)
    det = (g00 * g11 - g01 * g01).clamp_min(1e-8)
    s0 = ((g11 * b0 - g01 * b1) / det).clamp(min=0.0)
    s1 = ((-g01 * b0 + g00 * b1) / det).clamp(min=0.0)
    q0 = torch.round(s0 * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)
    q1 = torch.round(s1 * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)
    recon = (q0 * T0 + q1 * T1).view(-1)[:n]
    return recon.reshape(orig).cpu()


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

    experiments = [
        ("spqt_1p_norm_g64_enc", lambda k, v: spqt_1p_norm_matched(v.to(device), 64) if is_enc_linear(k, v) else v, "_enc"),
        ("spqt_1p_norm_g32_enc", lambda k, v: spqt_1p_norm_matched(v.to(device), 32) if is_enc_linear(k, v) else v, "_enc"),
        ("spqt_1p_norm_g64_ff_only", lambda k, v: spqt_1p_norm_matched(v.to(device), 64) if ("feed_forward" in k and v.dim() >= 2) else v, "_enc"),
        ("phoenix_2p_ls_g64_enc", lambda k, v: phoenix_2p_joint_ls(v.to(device), 64) if is_enc_linear(k, v) else v, "_enc"),
        ("phoenix_2p_ls_g32_enc", lambda k, v: phoenix_2p_joint_ls(v.to(device), 32) if is_enc_linear(k, v) else v, "_enc"),
        ("phoenix_2p_ls_g64_no_pos", lambda k, v: phoenix_2p_joint_ls(v.to(device), 64) if (is_enc_linear(k, v) and "linear_pos" not in k) else v, "_enc"),
        ("phoenix_2p_ls_g64_no_attn", lambda k, v: phoenix_2p_joint_ls(v.to(device), 64) if (v.dim() >= 2 and not k.endswith(".pos") and any(x in k for x in ("feed_forward", "conv_module", "nonlin_attention"))) else v, "_enc"),
    ]

    out_all = {}
    for name, fn, mode in experiments:
        sd_var = {k: fn(k, v) for k, v in base_sd.items()}
        tzf_path = VAR_DIR / f"{name}.tzf"
        export_tzf3(tzf_path, sd_var, cfg_json, tokens, mode)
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
        out_all[name] = m
        print(f"{name:26s}: WER={m['wer_pct']:6.2f}% CER={m['cer_pct']:6.2f}% ({m['err_words']}/{m['total_words']})")
        tzf_path.unlink(missing_ok=True)
    (EVAL_DIR / "ablation_results.json").write_text(json.dumps(out_all, indent=2) + "\n")


if __name__ == "__main__":
    main()
