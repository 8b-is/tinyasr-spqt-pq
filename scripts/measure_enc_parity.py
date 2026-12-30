#!/usr/bin/env python3
"""Measure real PyTorch Zipformer2 encoder activation parity (Cosine & SNR) across f32, INT4, 1P-SPQT, 2P-Phoenix-2."""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import safetensors.torch as st
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "upstream/hf-tinyasr/train"))

from ablate_layers import phoenix_2p_joint_ls, spqt_1p_norm_matched
from model_io import read_tzf
from quantize_and_eval import is_enc_linear, quant_spqt_recon
from zipformer_torch_eval import CKPT_DIR, build_model_from_config, kaldi_fbank_80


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
    f32_sd = st.load_file(str(CKPT_DIR / "model.safetensors"))
    _, int4_sd = read_tzf(ROOT / "eval_data/en-es-it-pt.tzf")

    clips = [(f"utt_{i:03d}", ROOT / f"eval_data/librispeech/utt_{i:03d}.wav") for i in range(10)]
    probe_env = os.environ.get("TINYASR_PROBE_WAV")
    if probe_env and Path(probe_env).exists():
        clips.insert(0, ("probe", Path(probe_env)))

    feats_list = []
    for cname, wp in clips:
        pcm, sr = sf.read(str(wp), dtype="float32")
        f = kaldi_fbank_80(pcm, sr).unsqueeze(0).cuda()
        feats_list.append((cname, f, torch.tensor([f.size(1)], device="cuda", dtype=torch.long)))

    def run_enc(sd):
        m = build_model_from_config(cfg_json)
        m.load_state_dict(sd, strict=False)
        m = m.cuda().eval()
        m._v5_lang = torch.tensor([0], device="cuda", dtype=torch.long)
        m.encoder._force_chunk = (-1, -1)
        outs = {}
        with torch.no_grad():
            for cname, f, fl in feats_list:
                e, _ = m.forward_encoder(f, fl)
                outs[cname] = e.cpu()
        return outs

    ref_outs = run_enc(f32_sd)
    variants = {
        "int4_upstream": {k: torch.from_numpy(v) for k, v in int4_sd.items()},
        "1p_spqt_g64_enc": {
            k: (quant_spqt_recon(v.cuda(), 1, 64) if is_enc_linear(k, v) else v)
            for k, v in f32_sd.items()
        },
        "1p_spqt_norm_g64_ff": {
            k: (spqt_1p_norm_matched(v.cuda(), 64) if ("feed_forward" in k and v.dim() >= 2) else v)
            for k, v in f32_sd.items()
        },
        "2p_phoenix_ls_g64_enc": {
            k: (phoenix_2p_joint_ls(v.cuda(), 64) if is_enc_linear(k, v) else v)
            for k, v in f32_sd.items()
        },
        "2p_phoenix_ls_g64_all2d": {
            k: (phoenix_2p_joint_ls(v.cuda(), 64) if (v.dim() >= 2 and not k.endswith(".pos") and "lang_embed" not in k) else v)
            for k, v in f32_sd.items()
        },
    }

    summary = {}
    for vname, sd in variants.items():
        outs = run_enc(sd)
        pebble_cos, pebble_snr = enc_metrics(ref_outs["pebble_tts_demo"], outs["pebble_tts_demo"])
        ls_cos = [enc_metrics(ref_outs[f"utt_{i:03d}"], outs[f"utt_{i:03d}"])[0] for i in range(10)]
        ls_snr = [enc_metrics(ref_outs[f"utt_{i:03d}"], outs[f"utt_{i:03d}"])[1] for i in range(10)]
        summary[vname] = {
            "pebble_cos": round(pebble_cos, 5),
            "pebble_snr_db": round(pebble_snr, 2),
            "librispeech10_cos_mean": round(float(np.mean(ls_cos)), 5),
            "librispeech10_snr_db_mean": round(float(np.mean(ls_snr)), 2),
        }
        print(f"{vname:25s} | pebble cos={pebble_cos:.5f} snr={pebble_snr:5.2f}dB | ls10 cos={np.mean(ls_cos):.5f} snr={np.mean(ls_snr):5.2f}dB")

    (ROOT / "eval_data/encoder_parity_zeroshot.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
