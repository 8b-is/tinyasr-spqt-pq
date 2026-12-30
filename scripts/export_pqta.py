#!/usr/bin/env python3
"""Pack TinyASR weights into CRC32-verified PQTA01 Base-243 SPQT containers (`1P-SPQT` & `2P-Phoenix-2`).

Zero-float wire layout matching crates/tinyasr-pq-augment/src/pqta.rs byte-for-byte.
"""
import gzip
import json
import math
import struct
import zlib
from pathlib import Path

import numpy as np
import safetensors.torch as st
import torch

ROOT = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT / "upstream/hf-tinyasr/checkpoints/float32/en-es-it-pt"
SKIP = ("simple_am_proj", "simple_lm_proj", "ctc_output", "attention_decoder", ".bypass_scale_unused")

PQTA_MAGIC = b"PQTA01"


def pack_base243_numpy(trits: np.ndarray) -> bytes:
    """Pack int8 trits {-1, 0, +1} -> Base-243 bytes (0..=242), 5 trits/byte little-endian."""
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


def lloyd_max_1p_q24(w_flat: torch.Tensor, g: int, norm_match: bool = True):
    n = w_flat.numel()
    pad = (-n) % g
    wp = torch.nn.functional.pad(w_flat, (0, pad)).view(-1, g) if pad else w_flat.view(-1, g)
    mean_abs = wp.abs().mean(dim=1, keepdim=True)
    tau = mean_abs * 0.68
    alpha = mean_abs.clone()
    for _ in range(4):
        mask = wp.abs() > tau
        cnt = mask.sum(dim=1, keepdim=True)
        act_sum = (wp.abs() * mask).sum(dim=1, keepdim=True)
        alpha = torch.where(cnt > 0, act_sum / cnt.clamp_min(1), mean_abs)
        tau = alpha * 0.5
    trits = torch.where(wp.abs() > tau, torch.sign(wp), torch.zeros_like(wp))
    if norm_match:
        wn = wp.norm(dim=1, keepdim=True)
        tn = trits.norm(dim=1, keepdim=True).clamp_min(1e-12)
        alpha = torch.where(trits.abs().sum(dim=1, keepdim=True) > 0, wn / tn, alpha)
    scales_q24 = torch.round(alpha.view(-1) * (1 << 24)).clamp(-2147483647, 2147483647).to(torch.int32)
    recon = (trits * (scales_q24.view(-1, 1).float() / float(1 << 24))).view(-1)[:n]
    return trits.view(-1)[:n].to(torch.int8), scales_q24, recon


def phoenix_2p_q24(w_flat: torch.Tensor, g: int, iters: int = 3):
    n = w_flat.numel()
    pad = (-n) % g
    wp = torch.nn.functional.pad(w_flat, (0, pad)).view(-1, g) if pad else w_flat.view(-1, g)
    t0, _, r0 = lloyd_max_1p_q24(w_flat, g, norm_match=False)
    t1, _, _ = lloyd_max_1p_q24(w_flat - r0, g, norm_match=False)
    T0 = torch.nn.functional.pad(t0.float(), (0, pad)).view(-1, g)
    T1 = torch.nn.functional.pad(t1.float(), (0, pad)).view(-1, g)
    s0 = (wp * T0).sum(dim=1, keepdim=True) / (T0 * T0).sum(dim=1, keepdim=True).clamp_min(1.0)
    s1 = ((wp - s0 * T0) * T1).sum(dim=1, keepdim=True) / (T1 * T1).sum(dim=1, keepdim=True).clamp_min(1.0)
    for _ in range(iters):
        g00 = (T0 * T0).sum(dim=1, keepdim=True) + 1e-8
        g11 = (T1 * T1).sum(dim=1, keepdim=True) + 1e-8
        g01 = (T0 * T1).sum(dim=1, keepdim=True)
        b0 = (T0 * wp).sum(dim=1, keepdim=True)
        b1 = (T1 * wp).sum(dim=1, keepdim=True)
        det = (g00 * g11 - g01 * g01).clamp_min(1e-8)
        s0 = ((g11 * b0 - g01 * b1) / det).clamp(min=0.0)
        s1 = ((-g01 * b0 + g00 * b1) / det).clamp(min=0.0)
        r0_tgt = wp - s1 * T1
        T0 = torch.where(r0_tgt.abs() > (s0 * 0.5), torch.sign(r0_tgt), torch.zeros_like(T0))
        r1_tgt = wp - s0 * T0
        T1 = torch.where(r1_tgt.abs() > (s1 * 0.5), torch.sign(r1_tgt), torch.zeros_like(T1))
    g00 = (T0 * T0).sum(dim=1, keepdim=True) + 1e-8
    g11 = (T1 * T1).sum(dim=1, keepdim=True) + 1e-8
    g01 = (T0 * T1).sum(dim=1, keepdim=True)
    b0 = (T0 * wp).sum(dim=1, keepdim=True)
    b1 = (T1 * wp).sum(dim=1, keepdim=True)
    det = (g00 * g11 - g01 * g01).clamp_min(1e-8)
    s0 = ((g11 * b0 - g01 * b1) / det).clamp(min=0.0)
    s1 = ((-g01 * b0 + g00 * b1) / det).clamp(min=0.0)
    q0 = torch.round(s0.view(-1) * (1 << 24)).clamp(-2147483647, 2147483647).to(torch.int32)
    q1 = torch.round(s1.view(-1) * (1 << 24)).clamp(-2147483647, 2147483647).to(torch.int32)
    r0_f = (T0 * (q0.view(-1, 1).float() / float(1 << 24))).view(-1)[:n]
    r1_f = (T1 * (q1.view(-1, 1).float() / float(1 << 24))).view(-1)[:n]
    return (
        t0.view(-1)[:n].to(torch.int8),
        T0.view(-1)[:n].to(torch.int8),
        T1.view(-1)[:n].to(torch.int8),
        q0,
        q1,
        r0_f + r1_f,
    )


def build_pqta(sd: dict[str, torch.Tensor], out_path: Path, mode_id: int, scope: str, planes: int, group_size: int = 64):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    body = bytearray()
    n_tensors = 0
    report = []

    for k, v in sd.items():
        if k.startswith(SKIP) or not v.is_floating_point():
            continue
        n_tensors += 1
        nb = k.encode("utf-8")
        dims = list(v.shape)
        w_cpu = v.float().contiguous()
        use_spqt = False
        if v.dim() >= 2 and not k.endswith(".pos"):
            if scope == "ff_only":
                use_spqt = "feed_forward" in k
            elif scope == "enc":
                use_spqt = any(x in k for x in ("feed_forward", "conv_module", "nonlin_attention", "self_attn"))
            elif scope == "all2d":
                use_spqt = True

        body.extend(struct.pack("<H", len(nb)))
        body.extend(nb)

        if not use_spqt:
            kind = 0
            tpayload = w_cpu.numpy().astype("<f4").tobytes()
            gs, np_cnt, fscore, snr_x10 = 0, 0, 0, 960
        else:
            wf = w_cpu.to(device).reshape(-1)
            sig_e = float((wf * wf).sum().item())
            mean_abs = float(wf.abs().mean().item())
            peak = float(wf.abs().max().item())
            p2m_x10 = min(9999, int(round(10.0 * peak / max(mean_abs, 1e-12))))
            if planes == 1:
                tr, sc, recon = lloyd_max_1p_q24(wf, group_size, norm_match=True)
                err_e = float(((wf - recon) ** 2).sum().item())
                snr_db = 10.0 * math.log10(sig_e / max(err_e, 1e-18)) if sig_e > 0 else 96.0
                kind, np_cnt = 1, 1
                tpayload = sc.cpu().numpy().astype("<i4").tobytes() + pack_base243_numpy(tr.cpu().numpy())
            else:
                _, t0, t1, s0, s1, recon = phoenix_2p_q24(wf, group_size)
                err_e = float(((wf - recon) ** 2).sum().item())
                snr_db = 10.0 * math.log10(sig_e / max(err_e, 1e-18)) if sig_e > 0 else 96.0
                kind, np_cnt = 2, 2
                p0 = s0.cpu().numpy().astype("<i4").tobytes() + pack_base243_numpy(t0.cpu().numpy())
                p1 = s1.cpu().numpy().astype("<i4").tobytes() + pack_base243_numpy(t1.cpu().numpy())
                tpayload = p0 + p1
            gs = group_size
            snr_x10 = max(-32768, min(32767, int(round(snr_db * 10.0))))
            fscore = min(32767, max(0, (p2m_x10 - 85) * 120))
            report.append({"name": k, "numel": v.numel(), "planes": np_cnt, "p2m_x10": p2m_x10, "snr_db": round(snr_db, 2), "bytes": len(tpayload)})

        body.extend(struct.pack("<BB", kind, len(dims)))
        for d in dims:
            body.extend(struct.pack("<I", d))
        body.extend(struct.pack("<IBHhII", gs, np_cnt, fscore, snr_x10, len(tpayload), zlib.crc32(tpayload) & 0xFFFFFFFF))
        body.extend(tpayload)

    body_bytes = bytes(body)
    hdr_prefix = struct.pack(
        "<6sBBIIIIIIII",
        PQTA_MAGIC,
        1,
        mode_id,
        n_tensors,
        group_size,
        4128,
        4,
        0,
        zlib.crc32(body_bytes) & 0xFFFFFFFF,
        0,
        0,
    ) + b"\x00\x00\x00\x00"
    assert len(hdr_prefix) == 44
    hcrc = struct.pack("<I", zlib.crc32(hdr_prefix) & 0xFFFFFFFF)
    full = hdr_prefix + hcrc + body_bytes
    out_path.write_bytes(full)
    gz_path = Path(str(out_path) + ".gz")
    with gzip.open(gz_path, "wb", compresslevel=6) as gz:
        gz.write(full)
    return len(full), gz_path.stat().st_size, report
