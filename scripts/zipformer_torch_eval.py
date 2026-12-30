#!/usr/bin/env python3
"""PyTorch Zipformer2 loader, Fbank extractor, activation parity evaluator, and STE QAT trainer on RTX 4090."""
import json
import math
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import safetensors.torch as st
import soundfile as sf
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
V9A_DIR = ROOT / "upstream/hf-tinyasr/train/zipformer_v9a"
CKPT_DIR = ROOT / "upstream/hf-tinyasr/checkpoints/float32/en-es-it-pt"


def install_shims():
    """Install minimal pure-PyTorch shims for k2, lhotse, and icefall.utils (no training binaries needed)."""
    k2_mod = types.ModuleType("k2")
    k2_mod.RaggedTensor = object

    def swoosh_l(x: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((), dtype=torch.float32, device=x.device)
        return (torch.logaddexp(z, x.float() - 4.0) - 0.08 * x.float() - 0.035).to(x.dtype)

    def swoosh_r(x: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((), dtype=torch.float32, device=x.device)
        return (torch.logaddexp(z, x.float() - 1.0) - 0.08 * x.float() - 0.313261687).to(x.dtype)

    k2_mod.swoosh_l = swoosh_l
    k2_mod.swoosh_l_forward = swoosh_l
    k2_mod.swoosh_r = swoosh_r
    k2_mod.swoosh_r_forward = swoosh_r
    sys.modules["k2"] = k2_mod

    lhotse_mod = types.ModuleType("lhotse")
    lhotse_ds = types.ModuleType("lhotse.dataset")
    lhotse_ds.SpecAugment = object
    sys.modules["lhotse"] = lhotse_mod
    sys.modules["lhotse.dataset"] = lhotse_ds

    icefall_mod = types.ModuleType("icefall")
    icefall_utils = types.ModuleType("icefall.utils")

    def make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
        n = lengths.size(0)
        ml = max_len if max_len > 0 else int(lengths.max().item())
        seq_range = torch.arange(0, ml, device=lengths.device, dtype=lengths.dtype)
        return seq_range.unsqueeze(0).expand(n, ml) >= lengths.unsqueeze(-1)

    def torch_autocast(**kwargs):
        if kwargs.get("enabled", True) and torch.cuda.is_available():
            return torch.amp.autocast("cuda", **{k: v for k, v in kwargs.items() if k != "device_type"})
        return nullcontext()

    def add_sos(y, sos_id):
        return y

    def time_warp(x, *a, **kw):
        return x

    icefall_utils.make_pad_mask = make_pad_mask
    icefall_utils.torch_autocast = torch_autocast
    icefall_utils.add_sos = add_sos
    icefall_utils.time_warp = time_warp
    sys.modules["icefall"] = icefall_mod
    sys.modules["icefall.utils"] = icefall_utils


def build_model_from_config(cfg_json: dict) -> nn.Module:
    install_shims()
    if str(V9A_DIR) not in sys.path:
        sys.path.insert(0, str(V9A_DIR))
    from decoder import Decoder
    from joiner import Joiner
    from model import AsrModel
    from scaling import ScheduledFloat
    from subsampling import Conv2dSubsampling
    from zipformer import Zipformer2

    rc = cfg_json["runtime_config"]
    n_stacks = rc["n_stacks"]
    tup = lambda k: tuple(rc[f"{k}.{i}"] for i in range(n_stacks))
    enc_dim = tup("encoder_dim")
    unmasked_dim = tuple(min(d, 256) for d in enc_dim)

    encoder_embed = Conv2dSubsampling(
        in_channels=80,
        out_channels=enc_dim[0],
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
    )
    encoder = Zipformer2(
        output_downsampling_factor=2,
        downsampling_factor=tup("downsampling_factor"),
        num_encoder_layers=tup("num_encoder_layers"),
        encoder_dim=enc_dim,
        encoder_unmasked_dim=unmasked_dim,
        query_head_dim=tup("query_head_dim"),
        pos_head_dim=tup("pos_head_dim"),
        value_head_dim=tup("value_head_dim"),
        pos_dim=rc["pos_dim"],
        num_heads=tup("num_heads"),
        feedforward_dim=tup("feedforward_dim"),
        cnn_module_kernel=tup("cnn_module_kernel"),
        dropout=ScheduledFloat((0.0, 0.3), (20000.0, 0.1)),
        warmup_batches=4000.0,
        causal=True,
        chunk_size=(16, 32, 64, -1),
        left_context_frames=(64, 128, 256, -1),
    )
    decoder = Decoder(
        vocab_size=rc["vocab"],
        decoder_dim=rc["decoder_dim"],
        blank_id=rc["blank"],
        context_size=rc["context"],
        lstm_hidden=0,
    )
    joiner = Joiner(
        encoder_dim=max(enc_dim),
        decoder_dim=rc["decoder_dim"],
        joiner_dim=rc["joiner_dim"],
        vocab_size=rc["vocab"],
        num_durations=0,
    )
    m = AsrModel(
        encoder_embed=encoder_embed,
        encoder=encoder,
        decoder=decoder,
        joiner=joiner,
        encoder_dim=max(enc_dim),
        decoder_dim=rc["decoder_dim"],
        vocab_size=rc["vocab"],
    )
    m.lang_embed = nn.Embedding(16, enc_dim[0])
    return m


def kaldi_fbank_80(pcm: np.ndarray, sr: int = 16000) -> torch.Tensor:
    """Exact match to dkaraush/tinyasr fbank.rs (Kaldi 80-bin log-mel, snip_edges=False)."""
    assert sr == 16000
    LEN, SHIFT, FFT, BINS = 400, 160, 512, 80
    n = len(pcm)
    num_frames = (n + SHIFT // 2) // SHIFT
    # Mirror-pad start/end once
    pad_left = LEN // 2 - SHIFT // 2  # 120
    pad_right = num_frames * SHIFT + LEN + pad_left
    idx = np.arange(-pad_left, pad_right)
    # reflect indexing matching fbank.rs
    while np.any((idx < 0) | (idx >= n)):
        idx = np.where(idx < 0, -idx - 1, idx)
        idx = np.where(idx >= n, 2 * n - 1 - idx, idx)
    sig = pcm[idx].astype(np.float32)

    i = np.arange(LEN, dtype=np.float64)
    window = ((0.5 - 0.5 * np.cos(2.0 * np.pi * i / (LEN - 1))) ** 0.85).astype(np.float32)

    mel_scale = lambda f: 1127.0 * math.log(1.0 + f / 700.0)
    lo, hi = mel_scale(20.0), mel_scale(8000.0 - 400.0)
    delta = (hi - lo) / (BINS + 1)
    fb = np.zeros((FFT // 2 + 1, BINS), dtype=np.float32)
    freqs = np.arange(FFT // 2, dtype=np.float64) * 16000.0 / FFT
    mels = np.array([mel_scale(f) for f in freqs])
    for b in range(BINS):
        l, c, r = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
        left = (mels > l) & (mels <= c)
        right = (mels > c) & (mels < r)
        fb[: FFT // 2, b][left] = ((mels[left] - l) / (c - l)).astype(np.float32)
        fb[: FFT // 2, b][right] = ((r - mels[right]) / (r - c)).astype(np.float32)

    # Frame extraction
    offsets = np.arange(num_frames)[:, None] * SHIFT + np.arange(LEN)[None, :]
    frames = sig[offsets]
    frames = frames - frames.mean(axis=1, keepdims=True)
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = frames - 0.97 * prev
    frames = frames * window[None, :]
    spec = np.fft.rfft(frames, n=FFT, axis=1)
    pow_spec = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)
    pow_spec[:, 0] = spec[:, 0].real ** 2
    energies = np.maximum(pow_spec @ fb, 1e-10)
    return torch.from_numpy(np.log(energies))


def main():
    cfg_json = json.loads((CKPT_DIR / "config.json").read_text())
    sd = st.load_file(str(CKPT_DIR / "model.safetensors"))
    m = build_model_from_config(cfg_json)
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print("Loaded PyTorch Zipformer2! missing:", missing, "unexpected:", unexpected)
    m = m.cuda().eval()

    # Check forward pass on utt_000.wav
    for wav_path in [
        str(ROOT / "eval_data/librispeech/utt_000.wav"),
    ]:
        pcm, sr = sf.read(wav_path, dtype="float32")
        feats = kaldi_fbank_80(pcm, sr).unsqueeze(0).cuda()
        feat_lens = torch.tensor([feats.size(1)], device="cuda", dtype=torch.long)
        m._v5_lang = torch.tensor([0], device="cuda", dtype=torch.long)
        m.encoder._force_chunk = (-1, -1)
        with torch.no_grad():
            enc, enc_lens = m.forward_encoder(feats, feat_lens)
        print(f"{Path(wav_path).name}: feats={tuple(feats.shape)} -> enc={tuple(enc.shape)} norm={enc.norm().item():.2f}")


if __name__ == "__main__":
    main()
