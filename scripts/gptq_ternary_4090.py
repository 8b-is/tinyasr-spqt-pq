#!/usr/bin/env python3
"""RTX 4090 Hessian-Aware GPTQ + Joint-LS Ternary Quantization (`1P-SPQT` & `2P-Phoenix-2`).

Collects exact per-layer input covariance H = X^T X from the frozen float32 Zipformer2
teacher on PolyAI/minds14 (disjoint from held-out LibriSpeech & pebble_tts_demo),
computes Cholesky inverse H^{-1}, and runs block-wise GPTQ error-compensation into
exact Q24-scaled Base-243 1-plane SPQT and 2-plane Phoenix-2 ternary weights.
"""
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import safetensors.torch as st
import soundfile as sf
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from export_pqta import build_pqta
from quantize_and_eval import BENCH_BIN, CKPT_DIR, EVAL_DIR, SKIP, VAR_DIR, eval_jsonl, export_tzf3, is_enc_linear
from zipformer_qat_4090 import load_minds14_fbanks
from zipformer_torch_eval import build_model_from_config, kaldi_fbank_80


def collect_hessians(model: nn.Module, samples: list[tuple[int, torch.Tensor]], max_clips: int = 80) -> dict[str, torch.Tensor]:
    from scaling import ActivationDropoutAndLinear

    hessians: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    hooks = []

    def make_hook(name: str, is_act: bool, act_name: str):
        def hook(_mod, inp, _out):
            x = inp[0].detach().float()
            if is_act:
                z = torch.zeros((), dtype=torch.float32, device=x.device)
                if act_name == "SwooshL":
                    x = torch.logaddexp(z, x - 4.0) - 0.08 * x - 0.035
                else:
                    x = torch.logaddexp(z, x - 1.0) - 0.08 * x - 0.313261687
            x2 = x.reshape(-1, x.shape[-1])
            n = x2.shape[0]
            if name not in hessians:
                hessians[name] = torch.zeros((x2.shape[1], x2.shape[1]), dtype=torch.float32, device=x.device)
                counts[name] = 0
            hessians[name].add_(x2.t() @ x2)
            counts[name] += n

        return hook

    for name, mod in model.named_modules():
        if any(p in name for p in ("feed_forward", "conv_module", "nonlin_attention", "self_attn")):
            if isinstance(mod, nn.Linear):
                hooks.append(mod.register_forward_hook(make_hook(name, False, "")))
            elif isinstance(mod, ActivationDropoutAndLinear):
                hooks.append(mod.register_forward_hook(make_hook(name, True, mod.activation)))

    model.encoder._force_chunk = (-1, -1)
    with torch.no_grad():
        for lid, fb in samples[:max_clips]:
            f = fb.unsqueeze(0).cuda()
            fl = torch.tensor([f.size(1)], device="cuda", dtype=torch.long)
            model._v5_lang = torch.tensor([lid], device="cuda", dtype=torch.long)
            model.forward_encoder(f, fl)

    for h in hooks:
        h.remove()
    for name in list(hessians.keys()):
        hessians[name] /= max(1, counts[name])
    return hessians


def quant_group_1p_weighted(w_blk: torch.Tensor, h_diag: torch.Tensor | None = None) -> torch.Tensor:
    """Weighted 1-plane Lloyd-Max ternary on (rows, g) block, Q24-rounded scale."""
    mean_abs = w_blk.abs().mean(dim=1, keepdim=True)
    tau = mean_abs * 0.68
    alpha = mean_abs.clone()
    for _ in range(4):
        mask = w_blk.abs() > tau
        cnt = mask.sum(dim=1, keepdim=True)
        act_sum = (w_blk.abs() * mask).sum(dim=1, keepdim=True)
        alpha = torch.where(cnt > 0, act_sum / cnt.clamp_min(1), mean_abs)
        tau = alpha * 0.5
    trits = torch.where(w_blk.abs() > tau, torch.sign(w_blk), torch.zeros_like(w_blk))
    if h_diag is not None:
        # Optimal weighted LS scale minimizing sum_j d_j (w_j - s t_j)^2
        d = h_diag.view(1, -1)
        num = (d * w_blk * trits).sum(dim=1, keepdim=True)
        den = (d * trits * trits).sum(dim=1, keepdim=True).clamp_min(1e-12)
        alpha = torch.where(trits.abs().sum(dim=1, keepdim=True) > 0, (num / den).clamp(min=0.0), alpha)
    q24 = torch.round(alpha * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)
    return trits * q24


def quant_group_2p_weighted(w_blk: torch.Tensor, h_diag: torch.Tensor | None = None, iters: int = 3) -> torch.Tensor:
    """Weighted 2-plane joint-LS Phoenix-2 ternary on (rows, g) block, Q24-rounded scales."""
    d = h_diag.view(1, -1) if h_diag is not None else torch.ones((1, w_blk.shape[1]), device=w_blk.device)
    r0_q = quant_group_1p_weighted(w_blk, h_diag)
    # Initial trits
    mean_abs0 = w_blk.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    t0 = torch.where(w_blk.abs() > (mean_abs0 * 0.34), torch.sign(w_blk), torch.zeros_like(w_blk))
    # Initialize from unweighted 2-plane then refine with d-weighted 2x2 LS
    s0 = (w_blk * t0).sum(dim=1, keepdim=True) / (t0 * t0).sum(dim=1, keepdim=True).clamp_min(1.0)
    res = w_blk - s0 * t0
    mean_abs1 = res.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
    t1 = torch.where(res.abs() > (mean_abs1 * 0.34), torch.sign(res), torch.zeros_like(res))

    for _ in range(iters):
        g00 = (d * t0 * t0).sum(dim=1, keepdim=True) + 1e-8
        g11 = (d * t1 * t1).sum(dim=1, keepdim=True) + 1e-8
        g01 = (d * t0 * t1).sum(dim=1, keepdim=True)
        b0 = (d * t0 * w_blk).sum(dim=1, keepdim=True)
        b1 = (d * t1 * w_blk).sum(dim=1, keepdim=True)
        det = (g00 * g11 - g01 * g01).clamp_min(1e-8)
        s0 = ((g11 * b0 - g01 * b1) / det).clamp(min=0.0)
        s1 = ((-g01 * b0 + g00 * b1) / det).clamp(min=0.0)
        r_for_0 = w_blk - s1 * t1
        t0 = torch.where(r_for_0.abs() > (s0 * 0.5), torch.sign(r_for_0), torch.zeros_like(t0))
        r_for_1 = w_blk - s0 * t0
        t1 = torch.where(r_for_1.abs() > (s1 * 0.5), torch.sign(r_for_1), torch.zeros_like(t1))

    g00 = (d * t0 * t0).sum(dim=1, keepdim=True) + 1e-8
    g11 = (d * t1 * t1).sum(dim=1, keepdim=True) + 1e-8
    g01 = (d * t0 * t1).sum(dim=1, keepdim=True)
    b0 = (d * t0 * w_blk).sum(dim=1, keepdim=True)
    b1 = (d * t1 * w_blk).sum(dim=1, keepdim=True)
    det = (g00 * g11 - g01 * g01).clamp_min(1e-8)
    s0 = ((g11 * b0 - g01 * b1) / det).clamp(min=0.0)
    s1 = ((-g01 * b0 + g00 * b1) / det).clamp(min=0.0)
    q0 = torch.round(s0 * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)
    q1 = torch.round(s1 * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)
    return q0 * t0 + q1 * t1


def gptq_quantize_matrix(w: torch.Tensor, h: torch.Tensor, planes: int, g: int = 64, percdamp: float = 0.02) -> torch.Tensor:
    """GPTQ Cholesky error-diffusion quantization into group-wise 1P or 2P ternary."""
    W = w.float().clone()
    rows, cols = W.shape
    H = h.float().clone()
    dead = torch.diag(H) == 0
    H[dead, dead] = 1.0
    W[:, dead] = 0.0

    damp = percdamp * torch.mean(torch.diag(H)).clamp_min(1e-8)
    diag_idx = torch.arange(cols, device=H.device)
    H[diag_idx, diag_idx] += damp
    try:
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)
    except RuntimeError:
        H[diag_idx, diag_idx] += damp * 10.0
        L = torch.linalg.cholesky(H)
        Hinv = torch.cholesky_inverse(L)
        Hinv = torch.linalg.cholesky(Hinv, upper=True)

    h_diag = torch.diag(H).clamp_min(1e-8)
    Q = torch.zeros_like(W)

    for i1 in range(0, cols, g):
        i2 = min(i1 + g, cols)
        count = i2 - i1
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]

        # Compute group scales once using weighted 1P or 2P on the compensated block W1
        if planes == 1:
            # First estimate group scale on W1, then do column-wise GPTQ error diffusion with fixed scales!
            mean_abs = W1.abs().mean(dim=1, keepdim=True)
            tau = mean_abs * 0.68
            alpha = mean_abs.clone()
            for _ in range(4):
                mask = W1.abs() > tau
                cnt = mask.sum(dim=1, keepdim=True)
                alpha = torch.where(cnt > 0, (W1.abs() * mask).sum(dim=1, keepdim=True) / cnt.clamp_min(1), mean_abs)
                tau = alpha * 0.5
            # Keep Frobenius norm balanced to prevent multi-layer signal decay
            t_init = torch.where(W1.abs() > tau, torch.sign(W1), torch.zeros_like(W1))
            d_blk = h_diag[i1:i2].view(1, -1)
            num = (d_blk * W1 * t_init).sum(dim=1, keepdim=True)
            den = (d_blk * t_init * t_init).sum(dim=1, keepdim=True).clamp_min(1e-12)
            s_grp = torch.where(t_init.abs().sum(dim=1, keepdim=True) > 0, (num / den).clamp(min=0.0), alpha)
            s_grp = torch.round(s_grp * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)

            for i in range(count):
                w_col = W1[:, i]
                d_ii = Hinv1[i, i].clamp_min(1e-8)
                t_col = torch.where(w_col.abs() > (s_grp.squeeze(1) * 0.5), torch.sign(w_col), torch.zeros_like(w_col))
                q_col = t_col * s_grp.squeeze(1)
                Q1[:, i] = q_col
                err = (w_col - q_col) / d_ii
                W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err
        else:
            # Estimate joint 2-plane scales (s0, s1) on W1, then diffuse column-wise over the 9-level ternary grid!
            mean_abs0 = W1.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
            t0 = torch.where(W1.abs() > (mean_abs0 * 0.34), torch.sign(W1), torch.zeros_like(W1))
            s0 = (W1 * t0).sum(dim=1, keepdim=True) / (t0 * t0).sum(dim=1, keepdim=True).clamp_min(1.0)
            res = W1 - s0 * t0
            mean_abs1 = res.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
            t1 = torch.where(res.abs() > (mean_abs1 * 0.34), torch.sign(res), torch.zeros_like(res))
            d_blk = h_diag[i1:i2].view(1, -1)
            for _ in range(3):
                g00 = (d_blk * t0 * t0).sum(dim=1, keepdim=True) + 1e-8
                g11 = (d_blk * t1 * t1).sum(dim=1, keepdim=True) + 1e-8
                g01 = (d_blk * t0 * t1).sum(dim=1, keepdim=True)
                b0 = (d_blk * t0 * W1).sum(dim=1, keepdim=True)
                b1 = (d_blk * t1 * W1).sum(dim=1, keepdim=True)
                det = (g00 * g11 - g01 * g01).clamp_min(1e-8)
                s0 = ((g11 * b0 - g01 * b1) / det).clamp(min=0.0)
                s1 = ((-g01 * b0 + g00 * b1) / det).clamp(min=0.0)
                r0 = W1 - s1 * t1
                t0 = torch.where(r0.abs() > (s0 * 0.5), torch.sign(r0), torch.zeros_like(t0))
                r1 = W1 - s0 * t0
                t1 = torch.where(r1.abs() > (s1 * 0.5), torch.sign(r1), torch.zeros_like(t1))
            s0_q = torch.round(s0 * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)
            s1_q = torch.round(s1 * (1 << 24)).clamp(-2147483647, 2147483647) / float(1 << 24)

            # All 9 exact levels representable by s0*{-1,0,1} + s1*{-1,0,1}
            s0v = s0_q.squeeze(1)
            s1v = s1_q.squeeze(1)
            grid = torch.stack([
                -s0v - s1v, -s0v, -s0v + s1v,
                -s1v, torch.zeros_like(s0v), s1v,
                s0v - s1v, s0v, s0v + s1v,
            ], dim=1)  # (rows, 9)

            for i in range(count):
                w_col = W1[:, i]
                d_ii = Hinv1[i, i].clamp_min(1e-8)
                idx_best = (w_col.unsqueeze(1) - grid).abs().argmin(dim=1)
                q_col = grid.gather(1, idx_best.unsqueeze(1)).squeeze(1)
                Q1[:, i] = q_col
                err = (w_col - q_col) / d_ii
                W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err

        Q[:, i1:i2] = Q1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    return Q.cpu()


def main():
    cfg_json = json.loads((CKPT_DIR / "config.json").read_text())
    tokens = json.loads((CKPT_DIR / "tokens.json").read_text())
    f32_sd = st.load_file(str(CKPT_DIR / "model.safetensors"))
    eou_raw = st.load_file(str(CKPT_DIR / "eou_head.dequantized.safetensors"))
    manifest = json.loads((EVAL_DIR / "librispeech/manifest.json").read_text())
    refs = {Path(x["wav"]).name: x["text"] for x in manifest}

    samples = load_minds14_fbanks(per_lang=25, max_sec=8.0)  # 100 clips across en/es/it/pt
    model = build_model_from_config(cfg_json)
    model.load_state_dict(f32_sd, strict=False)
    model = model.cuda().eval()

    t0 = time.time()
    hessians = collect_hessians(model, samples, max_clips=100)
    print(f"Collected {len(hessians)} exact Zipformer2 layer Hessians on RTX 4090 in {time.time()-t0:.1f}s")

    base_sd = {k: v.float().contiguous() for k, v in f32_sd.items() if not k.startswith(SKIP)}
    for k, v in eou_raw.items():
        base_sd[k] = v.float().contiguous()

    # Check both 2P-Phoenix-2 GPTQ (enc) AND 1P-SPQT GPTQ (ff_only & no_attn & enc)
    configs = [
        ("gptq_2p_g64_enc", "enc", 2, 64),
        ("gptq_2p_g128_enc", "enc", 2, 128),
        ("gptq_1p_g64_ff", "ff_only", 1, 64),
        ("gptq_1p_g64_no_attn", "no_attn", 1, 64),
        ("gptq_1p_g64_enc", "enc", 1, 64),
    ]

    results = {}
    for name, scope, planes, g in configs:
        t1 = time.time()
        sd_out = {}
        for k, v in base_sd.items():
            mod_name = k.rsplit(".", 1)[0]
            do_q = False
            if v.dim() == 2 and not k.endswith(".pos") and mod_name in hessians:
                if scope == "enc":
                    do_q = True
                elif scope == "ff_only":
                    do_q = "feed_forward" in k
                elif scope == "no_attn":
                    do_q = any(x in k for x in ("feed_forward", "conv_module", "nonlin_attention"))
            if do_q:
                sd_out[k] = gptq_quantize_matrix(v.cuda(), hessians[mod_name], planes, g=g)
            else:
                sd_out[k] = v

        tzf_path = VAR_DIR / f"{name}.tzf"
        export_tzf3(tzf_path, sd_out, cfg_json, tokens, f"{name}_enc")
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
        m["quant_s"] = round(time.time() - t1, 2)
        results[name] = m
        print(f"GPTQ {name:22s}: WER={m['wer_pct']:6.2f}% CER={m['cer_pct']:6.2f}% ({m['err_words']}/{m['total_words']}) [{m['quant_s']}s]")
        st.save_file({k: v.cpu() for k, v in sd_out.items() if not k.startswith("eou_head.")}, str(VAR_DIR / f"{name}_dequant.safetensors"))
        tzf_path.unlink(missing_ok=True)

    (EVAL_DIR / "gptq_wer_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
