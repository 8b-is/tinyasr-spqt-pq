#!/usr/bin/env python3
"""Build, pack, and end-to-end verify release PQTA01 artifacts directly through Rust tinyasr-pq-bench.

Zero gap between shipped .pqta artifacts and benchmarked numbers:
1. Calibrates 270 Zipformer2 layer Hessians on PolyAI/minds14 (disjoint from held-out eval sets).
2. Quantizes weights directly into exact Q24-scaled Base-243 trits (1P-SPQT, Fracture-Hybrid, 2P-Phoenix-2)
   and Int8PerRowQ24 (embed/decoder/joiner), preserving non-linear tensors as RawF32Bits.
3. Writes CRC32-verified PQTA01 containers (.pqta and .pqta.gz).
4. Runs Rust `tinyasr-pq-bench pqta-eval` directly on the .pqta files across:
   - LibriSpeech dev-clean dummy (73 clips, 481s, English)
   - Minds14 held-out (es, it, pt, 20 clips each)
5. Measures RTX 4090 encoder activation Cosine & SNR on pebble_tts_demo.wav & LibriSpeech.
"""
import gzip
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import safetensors.torch as st
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "upstream/hf-tinyasr/train"))

from gptq_ternary_4090 import collect_hessians
from model_io import read_tzf
from quantize_and_eval import BENCH_BIN, CKPT_DIR, EVAL_DIR, SKIP, edit_distance, eval_jsonl
from zipformer_qat_4090 import load_minds14_fbanks
from zipformer_torch_eval import build_model_from_config, kaldi_fbank_80

REL_DIR = ROOT / "release_artifacts"
REL_DIR.mkdir(parents=True, exist_ok=True)
PQTA_MAGIC = b"PQTA01"


def pack_base243_numpy(trits: np.ndarray) -> bytes:
    n = len(trits)
    rem = (-n) % 5
    if rem:
        trits = np.pad(trits, (0, rem), constant_values=0)
    digits = (trits.astype(np.uint16) + 1).reshape(-1, 5)
    vals = (
        digits[:, 0]
        + digits[:, 1] * 3
        + digits[:, 2] * 9
        + digits[:, 3] * 27
        + digits[:, 4] * 81
    ).astype(np.uint8)
    return vals.tobytes()


def choose_group_size(cols: int, g: int) -> int:
    cands = [d for d in range(16, min(cols, 256) + 1) if cols % d == 0 and d <= g]
    if cands:
        return max(cands)
    cands2 = [d for d in range(16, min(cols, 256) + 1) if cols % d == 0]
    if cands2:
        return max(cands2)
    return min(max(cols, 16), 256)


def quant_1p_norm_exact(w: torch.Tensor, g: int):
    """1-plane Lloyd-Max with group Frobenius norm matching -> exact (trits, scales_q24, recon)."""
    rows, cols = w.shape
    gs = choose_group_size(cols, g)
    assert 16 <= gs <= 256 and cols % gs == 0, f"bad gs={gs} for shape={w.shape}"
    wp = w.float().reshape(-1, gs)
    mean_abs = wp.abs().mean(dim=1, keepdim=True)
    tau = mean_abs * 0.68
    alpha = mean_abs.clone()
    for _ in range(4):
        mask = wp.abs() > tau
        cnt = mask.sum(dim=1, keepdim=True)
        alpha = torch.where(cnt > 0, (wp.abs() * mask).sum(dim=1, keepdim=True) / cnt.clamp_min(1), mean_abs)
        tau = alpha * 0.5
    trits = torch.where(wp.abs() > tau, torch.sign(wp), torch.zeros_like(wp))
    wn = wp.norm(dim=1, keepdim=True)
    tn = trits.norm(dim=1, keepdim=True).clamp_min(1e-12)
    alpha_fm = torch.where(trits.abs().sum(dim=1, keepdim=True) > 0, wn / tn, alpha)
    q24 = torch.round(alpha_fm.view(-1) * (1 << 24)).clamp(-2147483647, 2147483647).to(torch.int32)
    recon = (trits * (q24.view(-1, 1).float() / float(1 << 24))).reshape(rows, cols)
    return gs, trits.reshape(-1).to(torch.int8), q24, recon


def gptq_quant_exact(w: torch.Tensor, h: torch.Tensor, planes: int, g: int = 64, percdamp: float = 0.02):
    """GPTQ Cholesky error-diffusion returning exact (gs, trits_planes, scales_q24_planes, recon)."""
    W = w.float().clone()
    rows, cols = W.shape
    gs = choose_group_size(cols, g)
    assert 16 <= gs <= 256 and cols % gs == 0, f"bad gs={gs} for shape={w.shape}"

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
    n_groups_per_row = cols // gs

    if planes == 1:
        T0_all = torch.zeros((rows, cols), dtype=torch.int8, device=W.device)
        S0_all = torch.zeros((rows, n_groups_per_row), dtype=torch.int32, device=W.device)
    else:
        T0_all = torch.zeros((rows, cols), dtype=torch.int8, device=W.device)
        T1_all = torch.zeros((rows, cols), dtype=torch.int8, device=W.device)
        S0_all = torch.zeros((rows, n_groups_per_row), dtype=torch.int32, device=W.device)
        S1_all = torch.zeros((rows, n_groups_per_row), dtype=torch.int32, device=W.device)

    for gi, i1 in enumerate(range(0, cols, gs)):
        i2 = i1 + gs
        W1 = W[:, i1:i2].clone()
        Q1 = torch.zeros_like(W1)
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        d_blk = h_diag[i1:i2].view(1, -1)

        if planes == 1:
            mean_abs = W1.abs().mean(dim=1, keepdim=True)
            tau = mean_abs * 0.68
            alpha = mean_abs.clone()
            for _ in range(4):
                mask = W1.abs() > tau
                cnt = mask.sum(dim=1, keepdim=True)
                alpha = torch.where(cnt > 0, (W1.abs() * mask).sum(dim=1, keepdim=True) / cnt.clamp_min(1), mean_abs)
                tau = alpha * 0.5
            t_init = torch.where(W1.abs() > tau, torch.sign(W1), torch.zeros_like(W1))
            num = (d_blk * W1 * t_init).sum(dim=1, keepdim=True)
            den = (d_blk * t_init * t_init).sum(dim=1, keepdim=True).clamp_min(1e-12)
            s_grp = torch.where(t_init.abs().sum(dim=1, keepdim=True) > 0, (num / den).clamp(min=0.0), alpha)
            q24 = torch.round(s_grp.view(-1) * (1 << 24)).clamp(-2147483647, 2147483647).to(torch.int32)
            S0_all[:, gi] = q24
            s_val = q24.float() / float(1 << 24)
            for i in range(gs):
                w_col = W1[:, i]
                d_ii = Hinv1[i, i].clamp_min(1e-8)
                t_col = torch.where(w_col.abs() > (s_val * 0.5), torch.sign(w_col), torch.zeros_like(w_col))
                T0_all[:, i1 + i] = t_col.to(torch.int8)
                q_col = t_col * s_val
                Q1[:, i] = q_col
                err = (w_col - q_col) / d_ii
                W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err
        else:
            mean_abs0 = W1.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
            t0 = torch.where(W1.abs() > (mean_abs0 * 0.34), torch.sign(W1), torch.zeros_like(W1))
            s0 = (W1 * t0).sum(dim=1, keepdim=True) / (t0 * t0).sum(dim=1, keepdim=True).clamp_min(1.0)
            res = W1 - s0 * t0
            mean_abs1 = res.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)
            t1 = torch.where(res.abs() > (mean_abs1 * 0.34), torch.sign(res), torch.zeros_like(res))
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

            q0 = torch.round(s0.view(-1) * (1 << 24)).clamp(-2147483647, 2147483647).to(torch.int32)
            q1 = torch.round(s1.view(-1) * (1 << 24)).clamp(-2147483647, 2147483647).to(torch.int32)
            S0_all[:, gi] = q0
            S1_all[:, gi] = q1
            s0v = q0.float() / float(1 << 24)
            s1v = q1.float() / float(1 << 24)
            # 9 exact (t0, t1) pairs
            t_pairs = torch.tensor(
                [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 0], [0, 1], [1, -1], [1, 0], [1, 1]],
                dtype=torch.int8,
                device=W.device,
            )
            grid = torch.stack(
                [-s0v - s1v, -s0v, -s0v + s1v, -s1v, torch.zeros_like(s0v), s1v, s0v - s1v, s0v, s0v + s1v],
                dim=1,
            )
            for i in range(gs):
                w_col = W1[:, i]
                d_ii = Hinv1[i, i].clamp_min(1e-8)
                idx_best = (w_col.unsqueeze(1) - grid).abs().argmin(dim=1)
                T0_all[:, i1 + i] = t_pairs[idx_best, 0]
                T1_all[:, i1 + i] = t_pairs[idx_best, 1]
                q_col = grid.gather(1, idx_best.unsqueeze(1)).squeeze(1)
                Q1[:, i] = q_col
                err = (w_col - q_col) / d_ii
                W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
                Err1[:, i] = err

        Q[:, i1:i2] = Q1
        if i2 < cols:
            W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]

    if planes == 1:
        return gs, [T0_all.reshape(-1)], [S0_all.reshape(-1)], Q.cpu()
    return gs, [T0_all.reshape(-1), T1_all.reshape(-1)], [S0_all.reshape(-1), S1_all.reshape(-1)], Q.cpu()


def quant_int8_per_row_q24(w: torch.Tensor):
    x = w.reshape(w.shape[0], -1).float()
    s = (x.abs().amax(-1, keepdim=True) / 127.0).clamp_min(1e-12)
    q24 = torch.round(s.view(-1) * (1 << 24)).clamp(1, 2147483647).to(torch.int32)
    s_q = (q24.view(-1, 1).float() / float(1 << 24)).clamp_min(1e-12)
    c = (x / s_q).round().clamp(-127, 127).to(torch.int8)
    recon = (c.float() * s_q).reshape(w.shape)
    return q24, c.reshape(-1), recon


def pack_pqta_archive(
    out_path: Path,
    mode_id: int,
    base_sd: dict[str, torch.Tensor],
    hessians: dict[str, torch.Tensor],
    policy_fn,
    default_g: int = 64,
):
    """Build PQTA01 directly from exact trits/scales and return (raw_bytes, gz_bytes, recon_sd, audit_rows)."""
    body = bytearray()
    recon_sd = {}
    audit_rows = []
    n_tensors = 0

    for k, v in base_sd.items():
        n_tensors += 1
        nb = k.encode("utf-8")
        dims = list(v.shape)
        w_cpu = v.float().contiguous()
        decision = policy_fn(k, w_cpu)

        body.extend(struct.pack("<H", len(nb)))
        body.extend(nb)

        if decision == "raw_f32":
            kind = 0
            gs, np_cnt, fscore, snr_x10 = 0, 0, 0, 960
            tpayload = w_cpu.numpy().astype("<f4").tobytes()
            recon_sd[k] = w_cpu
        elif decision == "int8_q24":
            kind = 3
            q24, codes, recon = quant_int8_per_row_q24(w_cpu)
            recon_sd[k] = recon
            cols = int(np.prod(dims[1:])) if len(dims) > 1 else dims[0]
            gs, np_cnt, fscore = cols, 1, 0
            sig_e = float((w_cpu * w_cpu).sum().item())
            err_e = float(((w_cpu - recon) ** 2).sum().item())
            snr_db = 10.0 * math.log10(sig_e / max(err_e, 1e-18)) if sig_e > 0 else 96.0
            snr_x10 = max(-32768, min(32767, int(round(snr_db * 10.0))))
            tpayload = q24.numpy().astype("<i4").tobytes() + codes.numpy().astype("int8").tobytes()
            audit_rows.append({"name": k, "kind": "int8_q24", "numel": v.numel(), "snr_db": round(snr_db, 2), "bytes": len(tpayload)})
        else:
            # ("1p_norm", g) or ("gptq_1p", g) or ("gptq_2p", g)
            method, g = decision
            wf = w_cpu.cuda()
            mod_name = k.rsplit(".", 1)[0]
            sig_e = float((wf * wf).sum().item())
            mean_abs = float(wf.abs().mean().item())
            peak = float(wf.abs().max().item())
            p2m_x10 = min(9999, int(round(10.0 * peak / max(mean_abs, 1e-12))))
            if method == "1p_norm":
                gs, tr0, sc0, recon = quant_1p_norm_exact(wf, g)
                tr_list, sc_list = [tr0], [sc0]
                kind, np_cnt = 1, 1
            elif method == "gptq_1p":
                gs, tr_list, sc_list, recon = gptq_quant_exact(wf, hessians[mod_name], 1, g=g)
                kind, np_cnt = 1, 1
            elif method == "gptq_2p":
                gs, tr_list, sc_list, recon = gptq_quant_exact(wf, hessians[mod_name], 2, g=g)
                kind, np_cnt = 2, 2
            else:
                raise ValueError(method)
            recon_sd[k] = recon.cpu()
            err_e = float(((w_cpu - recon_sd[k]) ** 2).sum().item())
            snr_db = 10.0 * math.log10(sig_e / max(err_e, 1e-18)) if sig_e > 0 else 96.0
            snr_x10 = max(-32768, min(32767, int(round(snr_db * 10.0))))
            fscore = min(32767, max(0, (p2m_x10 - 85) * 120))
            parts = []
            for sc, tr in zip(sc_list, tr_list):
                parts.append(sc.cpu().numpy().astype("<i4").tobytes() + pack_base243_numpy(tr.cpu().numpy()))
            tpayload = b"".join(parts)
            audit_rows.append({"name": k, "kind": method, "gs": gs, "planes": np_cnt, "numel": v.numel(), "p2m_x10": p2m_x10, "snr_db": round(snr_db, 2), "bytes": len(tpayload)})

        body.extend(struct.pack("<BB", kind, len(dims)))
        for d in dims:
            body.extend(struct.pack("<I", d))
        body.extend(struct.pack("<IBHhII", gs, np_cnt, fscore, snr_x10, len(tpayload), zlib.crc32(tpayload) & 0xFFFFFFFF))
        body.extend(tpayload)

    body_bytes = bytes(body)
    hdr_prefix = (
        struct.pack(
            "<6sBBIIIIIIII",
            PQTA_MAGIC,
            1,
            mode_id,
            n_tensors,
            default_g,
            4128,
            4,
            0,
            zlib.crc32(body_bytes) & 0xFFFFFFFF,
            0,
            0,
        )
        + b"\x00\x00\x00\x00"
    )
    hcrc = struct.pack("<I", zlib.crc32(hdr_prefix) & 0xFFFFFFFF)
    full = hdr_prefix + hcrc + body_bytes
    out_path.write_bytes(full)
    gz_path = Path(str(out_path) + ".gz")
    with gzip.open(gz_path, "wb", compresslevel=6) as gz:
        gz.write(full)
    return len(full), gz_path.stat().st_size, recon_sd, audit_rows


def norm_multi(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^\w\s]+", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def eval_multi_jsonl(jsonl_path: Path, refs: dict[str, str]):
    tot_w, err_w = 0, 0
    tot_c, err_c = 0, 0
    tot_dur, tot_dec = 0.0, 0.0
    for line in jsonl_path.read_text().splitlines():
        r = json.loads(line)
        ref = norm_multi(refs[Path(r["wav"]).name])
        hyp = norm_multi(r["text"])
        rw, hw = ref.split(), hyp.split()
        tot_w += len(rw)
        err_w += edit_distance(rw, hw)
        tot_c += len(ref)
        err_c += edit_distance(list(ref), list(hyp))
        tot_dur += r["dur_s"]
        tot_dec += r["decode_ms"] / 1000.0
    return {
        "wer_pct": round(100.0 * err_w / max(1, tot_w), 2),
        "cer_pct": round(100.0 * err_c / max(1, tot_c), 2),
        "err_words": err_w,
        "total_words": tot_w,
        "rtf": round(tot_dec / max(1e-6, tot_dur), 5),
        "audio_s": round(tot_dur, 3),
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def enc_metrics(ref: torch.Tensor, hyp: torch.Tensor) -> tuple[float, float]:
    r = ref.float().reshape(-1)
    h = hyp.float().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(r, h, dim=0).item()
    sig_e = (r * r).sum().item()
    err_e = ((r - h) ** 2).sum().item()
    snr = 10.0 * math.log10(sig_e / max(err_e, 1e-18))
    return cos, snr


def main():
    cfg_json = json.loads((CKPT_DIR / "config.json").read_text())
    f32_raw = st.load_file(str(CKPT_DIR / "model.safetensors"))
    eou_raw = st.load_file(str(CKPT_DIR / "eou_head.dequantized.safetensors"))
    base_sd = {k: v.float().contiguous() for k, v in f32_raw.items() if not k.startswith(SKIP)}
    for k, v in eou_raw.items():
        base_sd[k] = v.float().contiguous()

    samples = load_minds14_fbanks(per_lang=25, max_sec=8.0)
    teacher = build_model_from_config(cfg_json)
    teacher.load_state_dict(f32_raw, strict=False)
    teacher = teacher.cuda().eval()
    hessians = collect_hessians(teacher, samples, max_clips=100)
    print(f"Collected {len(hessians)} Hessians")

    # Prepare activation parity reference clips
    clips = [(f"utt_{i:03d}", EVAL_DIR / f"librispeech/utt_{i:03d}.wav") for i in range(10)]
    probe_env = os.environ.get("TINYASR_PROBE_WAV")
    if probe_env and Path(probe_env).exists():
        clips.insert(0, ("probe", Path(probe_env)))
    feats_list = []
    for cname, wp in clips:
        pcm, sr = sf.read(str(wp), dtype="float32")
        f = kaldi_fbank_80(pcm, sr).unsqueeze(0).cuda()
        feats_list.append((cname, f, torch.tensor([f.size(1)], device="cuda", dtype=torch.long)))

    def measure_enc(sd_dict):
        m = build_model_from_config(cfg_json)
        m.load_state_dict(sd_dict, strict=False)
        m = m.cuda().eval()
        m._v5_lang = torch.tensor([0], device="cuda", dtype=torch.long)
        m.encoder._force_chunk = (-1, -1)
        outs = {}
        with torch.no_grad():
            for cname, f, fl in feats_list:
                e, _ = m.forward_encoder(f, fl)
                outs[cname] = e.cpu()
        return outs

    ref_outs = measure_enc(f32_raw)
    _, int4_sd = read_tzf(EVAL_DIR / "en-es-it-pt.tzf")
    int4_outs = measure_enc({k: torch.from_numpy(v) for k, v in int4_sd.items()})
    int4_peb = enc_metrics(ref_outs["probe"], int4_outs["probe"]) if "probe" in ref_outs else (0.0, 0.0)
    int4_ls_cos = np.mean([enc_metrics(ref_outs[f"utt_{i:03d}"], int4_outs[f"utt_{i:03d}"])[0] for i in range(10)])
    int4_ls_snr = np.mean([enc_metrics(ref_outs[f"utt_{i:03d}"], int4_outs[f"utt_{i:03d}"])[1] for i in range(10)])

    ls_manifest = json.loads((EVAL_DIR / "librispeech/manifest.json").read_text())
    ls_refs = {Path(x["wav"]).name: x["text"] for x in ls_manifest}
    m14_manifest = json.loads((EVAL_DIR / "minds14_heldout/manifest.json").read_text())

    def policy_spqt1_ff_int8(k, v):
        mod_name = k.rsplit(".", 1)[0]
        if v.dim() == 2 and not k.endswith(".pos") and "feed_forward" in k and mod_name in hessians:
            return ("1p_norm", 64)
        if v.dim() == 2 and not k.endswith(".pos") and mod_name in hessians:
            return "int8_q24"
        if v.dim() >= 2 and not k.endswith(".pos") and k.startswith(("encoder_embed.", "decoder.", "joiner.")):
            return "int8_q24"
        return "raw_f32"

    def policy_spqt1_enc(k, v):
        mod_name = k.rsplit(".", 1)[0]
        if v.dim() == 2 and not k.endswith(".pos") and mod_name in hessians:
            return ("gptq_1p", 64)
        if v.dim() >= 2 and not k.endswith(".pos") and k.startswith(("encoder_embed.", "decoder.", "joiner.")):
            return "int8_q24"
        return "raw_f32"

    def policy_hybrid_g64(k, v):
        mod_name = k.rsplit(".", 1)[0]
        if v.dim() == 2 and not k.endswith(".pos") and mod_name in hessians:
            if "feed_forward" in k:
                return ("1p_norm", 64)
            return ("gptq_2p", 64)
        if v.dim() >= 2 and not k.endswith(".pos") and k.startswith(("encoder_embed.", "decoder.", "joiner.")):
            return "int8_q24"
        return "raw_f32"

    def policy_hybrid_g32(k, v):
        mod_name = k.rsplit(".", 1)[0]
        if v.dim() == 2 and not k.endswith(".pos") and mod_name in hessians:
            if "feed_forward" in k:
                return ("1p_norm", 64)
            return ("gptq_2p", 32)
        if v.dim() >= 2 and not k.endswith(".pos") and k.startswith(("encoder_embed.", "decoder.", "joiner.")):
            return "int8_q24"
        return "raw_f32"

    def policy_phoenix2_g128(k, v):
        mod_name = k.rsplit(".", 1)[0]
        if v.dim() == 2 and not k.endswith(".pos") and mod_name in hessians:
            return ("gptq_2p", 128)
        if v.dim() >= 2 and not k.endswith(".pos") and k.startswith(("encoder_embed.", "decoder.", "joiner.", "eou_head.")):
            return "int8_q24"
        return "raw_f32"

    def policy_phoenix2_g64(k, v):
        mod_name = k.rsplit(".", 1)[0]
        if v.dim() == 2 and not k.endswith(".pos") and mod_name in hessians:
            return ("gptq_2p", 64)
        if v.dim() >= 2 and not k.endswith(".pos") and k.startswith(("encoder_embed.", "decoder.", "joiner.")):
            return "int8_q24"
        return "raw_f32"

    specs = [
        ("en-es-it-pt-phoenix2-g128.pqta", 2, policy_phoenix2_g128, 128),
        ("en-es-it-pt-phoenix2-g64.pqta", 2, policy_phoenix2_g64, 64),
        ("en-es-it-pt-spqt1-ff-int8.pqta", 3, policy_spqt1_ff_int8, 64),
        ("en-es-it-pt-fracture-hybrid-g32.pqta", 3, policy_hybrid_g32, 32),
        ("en-es-it-pt-fracture-hybrid.pqta", 3, policy_hybrid_g64, 64),
        ("en-es-it-pt-spqt1-enc.pqta", 1, policy_spqt1_enc, 64),
    ]

    runtime_f32_tensor_bytes = sum(v.numel() * 4 for v in base_sd.values())
    ckpt_safetensors_bytes = (CKPT_DIR / "model.safetensors").stat().st_size

    # Evaluate FP32 & INT4 baselines across EN + ES + IT + PT
    f32_multi = {}
    int4_multi = {}
    for L in ("es", "it", "pt"):
        refs_l = {Path(x["wav"]).name: x["text"] for x in m14_manifest[L]}
        f32_multi[L] = eval_multi_jsonl(EVAL_DIR / f"minds14_heldout/{L}_f32.jsonl", refs_l)
        int4_multi[L] = eval_multi_jsonl(EVAL_DIR / f"minds14_heldout/{L}_int4.jsonl", refs_l)

    summary = {
        "fp32_baseline": {
            "runtime_tensor_bytes": runtime_f32_tensor_bytes,
            "checkpoint_safetensors_bytes": ckpt_safetensors_bytes,
            "librispeech_en": eval_jsonl(EVAL_DIR / "variants/f32_baseline_results.jsonl", ls_refs),
            "minds14_multi": f32_multi,
        },
        "int4_upstream": {
            "gz_bytes": (ROOT / "upstream/hf-tinyasr/models/en-es-it-pt.tzf.gz").stat().st_size,
            "raw_bytes": (EVAL_DIR / "en-es-it-pt.tzf").stat().st_size,
            "librispeech_en": eval_jsonl(EVAL_DIR / "baseline_int4_results.jsonl", ls_refs),
            "minds14_multi": int4_multi,
            "pebble_cos": round(int4_peb[0], 5),
            "pebble_snr_db": round(int4_peb[1], 2),
            "ls10_cos": round(float(int4_ls_cos), 5),
            "ls10_snr_db": round(float(int4_ls_snr), 2),
        },
    }

    for fname, mode_id, pfn, dg in specs:
        out_p = REL_DIR / fname
        gz_p = Path(str(out_p) + ".gz")
        raw_b, gz_b, recon_sd, audit_rows = pack_pqta_archive(out_p, mode_id, base_sd, hessians, pfn, dg)

        # Verify via Rust verify-pqta (CRC32 + Base-243)
        ver = subprocess.run(
            [str(BENCH_BIN), "verify-pqta", str(out_p)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        ver_json = json.loads(ver.stdout.strip())

        # Evaluate LibriSpeech directly from .pqta through Rust pqta-eval!
        ls_jsonl = REL_DIR / f"{fname}.ls.jsonl"
        subprocess.run(
            [
                str(BENCH_BIN),
                "pqta-eval",
                str(out_p),
                str(EVAL_DIR / "en-es-it-pt.tzf"),
                str(EVAL_DIR / "silero_vad.onnx"),
                "en",
                "4",
                "8",
                str(EVAL_DIR / "librispeech_list.txt"),
                str(ls_jsonl),
            ],
            cwd=str(ROOT),
            check=True,
        )
        ls_m = eval_jsonl(ls_jsonl, ls_refs)

        # Evaluate Minds14 es/it/pt directly from .pqta through Rust pqta-eval!
        multi_wer = {}
        for L in ("es", "it", "pt"):
            m_jsonl = REL_DIR / f"{fname}.{L}.jsonl"
            subprocess.run(
                [
                    str(BENCH_BIN),
                    "pqta-eval",
                    str(out_p),
                    str(EVAL_DIR / "en-es-it-pt.tzf"),
                    str(EVAL_DIR / "silero_vad.onnx"),
                    L,
                    "4",
                    "8",
                    str(EVAL_DIR / f"minds14_heldout/{L}_list.txt"),
                    str(m_jsonl),
                ],
                cwd=str(ROOT),
                check=True,
            )
            refs_l = {Path(x["wav"]).name: x["text"] for x in m14_manifest[L]}
            multi_wer[L] = eval_multi_jsonl(m_jsonl, refs_l)

        # Measure RTX 4090 encoder cosine & SNR
        hyp_outs = measure_enc(recon_sd)
        peb = enc_metrics(ref_outs["probe"], hyp_outs["probe"]) if "probe" in ref_outs else (0.0, 0.0)
        ls_cos = np.mean([enc_metrics(ref_outs[f"utt_{i:03d}"], hyp_outs[f"utt_{i:03d}"])[0] for i in range(10)])
        ls_snr = np.mean([enc_metrics(ref_outs[f"utt_{i:03d}"], hyp_outs[f"utt_{i:03d}"])[1] for i in range(10)])

        summary[fname] = {
            "raw_bytes": raw_b,
            "gz_bytes": gz_b,
            "raw_sha256": sha256_file(out_p),
            "gz_sha256": sha256_file(gz_p),
            "compression_vs_runtime_f32_raw_x": round(runtime_f32_tensor_bytes / raw_b, 2),
            "compression_vs_runtime_f32_gz_x": round(runtime_f32_tensor_bytes / gz_b, 2),
            "compression_vs_ckpt_f32_gz_x": round(ckpt_safetensors_bytes / gz_b, 2),
            "size_vs_int4_raw_pct": round(100.0 * raw_b / summary["int4_upstream"]["raw_bytes"], 2),
            "size_vs_int4_gz_pct": round(100.0 * gz_b / summary["int4_upstream"]["gz_bytes"], 2),
            "rust_pqta_verify": ver_json,
            "librispeech_en": ls_m,
            "minds14_multi": multi_wer,
            "pebble_cos": round(peb[0], 5),
            "pebble_snr_db": round(peb[1], 2),
            "ls10_cos": round(float(ls_cos), 5),
            "ls10_snr_db": round(float(ls_snr), 2),
        }
        (REL_DIR / f"{fname}.audit.json").write_text(json.dumps(audit_rows, indent=2) + "\n")
        print(
            f"PACKED & VERIFIED {fname}: raw={raw_b/1e6:.2f}MB gz={gz_b/1e6:.2f}MB | "
            f"EN WER={ls_m['wer_pct']:.2f}% CER={ls_m['cer_pct']:.2f}% | "
            f"ES={multi_wer['es']['wer_pct']:.2f}% IT={multi_wer['it']['wer_pct']:.2f}% PT={multi_wer['pt']['wer_pct']:.2f}% | "
            f"ls10_cos={ls_cos:.5f} snr={ls_snr:.2f}dB"
        )

    (REL_DIR / "release_benchmarks.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
