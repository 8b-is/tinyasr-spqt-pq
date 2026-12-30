#!/usr/bin/env python3
"""RTX 4090 Teacher-Student STE QAT / Distillation for TinyASR (1P-SPQT & 2P-Phoenix-2).

Calibrated strictly on PolyAI/minds14 (en-US, es-ES, it-IT, pt-PT), keeping
librispeech_asr_dummy and pebble_tts_demo.wav 100% unseen held-out!
"""
import io
import json
import math
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import safetensors.torch as st
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from ablate_layers import phoenix_2p_joint_ls, spqt_1p_norm_matched
from quantize_and_eval import (
    BENCH_BIN,
    CKPT_DIR,
    EVAL_DIR,
    SKIP,
    VAR_DIR,
    eval_jsonl,
    export_tzf3,
    is_enc_linear,
    lloyd_max_ternary_group,
)
from zipformer_torch_eval import build_model_from_config, kaldi_fbank_80


def resample_8k_to_16k(x: np.ndarray) -> np.ndarray:
    t = torch.from_numpy(x).float().view(1, 1, -1)
    y = F.interpolate(t, scale_factor=2.0, mode="linear", align_corners=False)
    return y.view(-1).numpy()


def load_minds14_fbanks(per_lang: int = 80, max_sec: float = 8.0) -> list[tuple[int, torch.Tensor]]:
    lang_map = [("en-US", 0), ("es-ES", 1), ("it-IT", 2), ("pt-PT", 3)]
    samples = []
    for hf_lang, lang_id in lang_map:
        p = hf_hub_download("PolyAI/minds14", f"{hf_lang}/train-00000-of-00001.parquet", repo_type="dataset")
        df = pq.read_table(p).to_pandas()
        cnt = 0
        for _, row in df.iterrows():
            arr, sr = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if sr == 8000:
                arr = resample_8k_to_16k(arr)
            elif sr != 16000:
                continue
            max_len = int(max_sec * 16000)
            if len(arr) < 16000:
                continue
            if len(arr) > max_len:
                arr = arr[:max_len]
            fb = kaldi_fbank_80(arr, 16000)
            samples.append((lang_id, fb))
            cnt += 1
            if cnt >= per_lang:
                break
    return samples


def ste_1p_norm(w: torch.Tensor, g: int = 64) -> torch.Tensor:
    with torch.no_grad():
        wf = w.detach().float().reshape(-1)
        n = wf.numel()
        t, alpha, _ = lloyd_max_ternary_group(wf, g)
        pad = (-n) % g
        wp = F.pad(wf, (0, pad)).view(-1, g)
        tp = F.pad(t.float(), (0, pad)).view(-1, g)
        wn = wp.norm(dim=1, keepdim=True)
        tn = tp.norm(dim=1, keepdim=True).clamp_min(1e-12)
        alpha_fm = torch.where(tp.abs().sum(dim=1, keepdim=True) > 0, wn / tn, alpha.view(-1, 1))
        wq = (tp * alpha_fm).view(-1)[:n].reshape(w.shape).to(w.dtype)
    return w + (wq - w).detach()


def ste_2p_ls(w: torch.Tensor, g: int = 64) -> torch.Tensor:
    with torch.no_grad():
        wq = phoenix_2p_joint_ls(w.detach(), g).to(device=w.device, dtype=w.dtype)
    return w + (wq - w).detach()


class SteTernaryLinear(nn.Module):
    def __init__(self, orig: nn.Linear, quant_fn, g: int):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.quant_fn = quant_fn
        self.g = g
        self.cached_wq = None

    def refresh_quant(self):
        with torch.no_grad():
            if self.quant_fn is ste_1p_norm:
                wf = self.weight.detach().float().reshape(-1)
                n = wf.numel()
                t, alpha, _ = lloyd_max_ternary_group(wf, self.g)
                pad = (-n) % self.g
                wp = F.pad(wf, (0, pad)).view(-1, self.g)
                tp = F.pad(t.float(), (0, pad)).view(-1, self.g)
                wn = wp.norm(dim=1, keepdim=True)
                tn = tp.norm(dim=1, keepdim=True).clamp_min(1e-12)
                alpha_fm = torch.where(tp.abs().sum(dim=1, keepdim=True) > 0, wn / tn, alpha.view(-1, 1))
                self.cached_wq = (tp * alpha_fm).view(-1)[:n].reshape(self.weight.shape).to(self.weight.dtype)
            else:
                self.cached_wq = phoenix_2p_joint_ls(self.weight.detach(), self.g, iters=2).to(
                    device=self.weight.device, dtype=self.weight.dtype
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        wq = self.cached_wq if self.cached_wq is not None else self.quant_fn(self.weight.detach(), self.g)
        w_eff = self.weight + (wq - self.weight).detach()
        return F.linear(x, w_eff, self.bias)


class SteActivationLinear(nn.Module):
    def __init__(self, orig, quant_fn, g: int):
        super().__init__()
        self.weight = orig.weight
        self.bias = orig.bias
        self.activation = orig.activation
        self.quant_fn = quant_fn
        self.g = g
        self.cached_wq = None

    def refresh_quant(self):
        with torch.no_grad():
            if self.quant_fn is ste_1p_norm:
                wf = self.weight.detach().float().reshape(-1)
                n = wf.numel()
                t, alpha, _ = lloyd_max_ternary_group(wf, self.g)
                pad = (-n) % self.g
                wp = F.pad(wf, (0, pad)).view(-1, self.g)
                tp = F.pad(t.float(), (0, pad)).view(-1, self.g)
                wn = wp.norm(dim=1, keepdim=True)
                tn = tp.norm(dim=1, keepdim=True).clamp_min(1e-12)
                alpha_fm = torch.where(tp.abs().sum(dim=1, keepdim=True) > 0, wn / tn, alpha.view(-1, 1))
                self.cached_wq = (tp * alpha_fm).view(-1)[:n].reshape(self.weight.shape).to(self.weight.dtype)
            else:
                self.cached_wq = phoenix_2p_joint_ls(self.weight.detach(), self.g, iters=2).to(
                    device=self.weight.device, dtype=self.weight.dtype
                )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = torch.zeros((), dtype=torch.float32, device=x.device)
        if self.activation == "SwooshL":
            act = (torch.logaddexp(z, x.float() - 4.0) - 0.08 * x.float() - 0.035).to(x.dtype)
        else:
            act = (torch.logaddexp(z, x.float() - 1.0) - 0.08 * x.float() - 0.313261687).to(x.dtype)
        wq = self.cached_wq if self.cached_wq is not None else self.quant_fn(self.weight.detach(), self.g)
        w_eff = self.weight + (wq - self.weight).detach()
        return F.linear(act, w_eff, self.bias)


def attach_ste(model: nn.Module, scope: str, quant_fn, g: int) -> list:
    from scaling import ActivationDropoutAndLinear

    wrappers = []
    for name, mod in list(model.named_modules()):
        is_lin = isinstance(mod, nn.Linear)
        is_act_lin = isinstance(mod, ActivationDropoutAndLinear)
        if is_lin or is_act_lin:
            if scope == "ff_only" and "feed_forward" not in name:
                continue
            if scope == "enc" and not any(x in name for x in ("feed_forward", "conv_module", "nonlin_attention", "self_attn")):
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = model.get_submodule(parent_name) if parent_name else model
            wrap = SteTernaryLinear(mod, quant_fn, g) if is_lin else SteActivationLinear(mod, quant_fn, g)
            wrap.refresh_quant()
            setattr(parent, attr, wrap)
            wrappers.append(wrap)
    return wrappers


def run_qat(mode_name: str, scope: str, planes: int, g: int, steps: int, lr: float, samples, cfg_json, f32_sd, tokens, refs):
    print(f"\n=== Running RTX 4090 STE QAT: {mode_name} (scope={scope}, planes={planes}, g={g}, steps={steps}) ===")
    teacher = build_model_from_config(cfg_json)
    teacher.load_state_dict(f32_sd, strict=False)
    teacher = teacher.cuda().eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = build_model_from_config(cfg_json)
    student.load_state_dict(f32_sd, strict=False)
    student = student.cuda().eval()  # Keep dropout/balancer deterministic, update weights via STE!

    quant_fn = ste_1p_norm if planes == 1 else ste_2p_ls
    wrappers = attach_ste(student, scope, quant_fn, g)
    print(f"Attached STE to {len(wrappers)} linear layers")

    # Train encoder + joiner bias/norms + shadow weights
    train_params = [p for n, p in student.named_parameters() if n.startswith("encoder.") or n.startswith("encoder_embed.")]
    for p in student.parameters():
        p.requires_grad_(False)
    for p in train_params:
        p.requires_grad_(True)

    opt = torch.optim.AdamW(train_params, lr=lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.05)

    rng = random.Random(42)
    t0 = time.time()
    vocab = cfg_json["runtime_config"]["vocab"]
    dec_ctx = cfg_json["runtime_config"]["context"]

    for step in range(1, steps + 1):
        batch = [rng.choice(samples) for _ in range(4)]
        max_t = max(fb.size(0) for _, fb in batch)
        feats = torch.zeros(len(batch), max_t, 80, device="cuda")
        flens = torch.zeros(len(batch), dtype=torch.long, device="cuda")
        langs = torch.zeros(len(batch), dtype=torch.long, device="cuda")
        for i, (lid, fb) in enumerate(batch):
            feats[i, : fb.size(0)] = fb.cuda()
            flens[i] = fb.size(0)
            langs[i] = lid

        chunk_cfg = (-1, -1) if (step % 2 == 0) else (32, 4)
        teacher._v5_lang = langs
        student._v5_lang = langs
        teacher.encoder._force_chunk = chunk_cfg
        student.encoder._force_chunk = chunk_cfg

        with torch.no_grad():
            enc_t, out_lens = teacher.forward_encoder(feats, flens)
            toks = torch.randint(0, vocab, (len(batch), 8), device="cuda")
            dec_t = teacher.decoder(toks, need_pad=True)

        enc_s, _ = student.forward_encoder(feats, flens)
        # Mask padding frames
        valid_len = int(out_lens.max().item())
        mask = torch.arange(valid_len, device="cuda").unsqueeze(0) < out_lens.unsqueeze(1)
        m3 = mask.unsqueeze(-1).float()
        mse = ((enc_s - enc_t) ** 2 * m3).sum() / m3.sum().clamp_min(1.0) / enc_t.size(-1)
        cos_loss = (1.0 - F.cosine_similarity(enc_s, enc_t, dim=-1)) * mask.float()
        cos_mean = cos_loss.sum() / mask.float().sum().clamp_min(1.0)

        # Joiner KL distillation on sampled time steps
        t_idx = torch.randint(0, max(1, enc_t.size(1)), (len(batch), 8), device="cuda")
        t_idx = torch.minimum(t_idx, (out_lens - 1).clamp_min(0).unsqueeze(1))
        e_t_sub = torch.gather(enc_t, 1, t_idx.unsqueeze(-1).expand(-1, -1, enc_t.size(-1)))
        e_s_sub = torch.gather(enc_s, 1, t_idx.unsqueeze(-1).expand(-1, -1, enc_s.size(-1)))
        with torch.no_grad():
            logits_t = teacher.joiner(e_t_sub.unsqueeze(2), dec_t[:, :8].unsqueeze(1))
            probs_t = F.softmax(logits_t, dim=-1)
        logits_s = student.joiner(e_s_sub.unsqueeze(2), dec_t[:, :8].unsqueeze(1))
        kl = F.kl_div(F.log_softmax(logits_s, dim=-1), probs_t, reduction="batchmean")

        loss = mse + 0.5 * cos_mean + 0.25 * kl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        sched.step()

        # Refresh quantized STE tensors every 4 steps (exact final refresh at end)
        if step % 4 == 0 or step == steps:
            for w in wrappers:
                w.refresh_quant()

        if step % 50 == 0 or step == steps:
            print(f"  step {step:3d}/{steps}: loss={loss.item():.4f} mse={mse.item():.4f} cos={1.0 - cos_mean.item():.4f} kl={kl.item():.4f} ({time.time()-t0:.1f}s)")

    # Extract final state dict with exact Q24-quantized ternary weights for wrapped layers
    eou_raw = st.load_file(str(CKPT_DIR / "eou_head.dequantized.safetensors"))
    f32_clean = {k: v.float().contiguous() for k, v in f32_sd.items() if not k.startswith(SKIP)}
    final_sd = {}
    stu_sd = student.state_dict()
    for k, v in f32_clean.items():
        if k in stu_sd:
            w = stu_sd[k].detach().cpu()
            if scope == "ff_only" and "feed_forward" in k and w.dim() >= 2:
                final_sd[k] = spqt_1p_norm_matched(w.cuda(), g) if planes == 1 else phoenix_2p_joint_ls(w.cuda(), g)
            elif scope == "enc" and is_enc_linear(k, w):
                final_sd[k] = spqt_1p_norm_matched(w.cuda(), g) if planes == 1 else phoenix_2p_joint_ls(w.cuda(), g)
            else:
                final_sd[k] = w
        else:
            final_sd[k] = v
    for k, v in eou_raw.items():
        final_sd[k] = v.float().contiguous()

    # Export TZF3 + evaluate WER on held-out LibriSpeech
    tzf_path = VAR_DIR / f"{mode_name}.tzf"
    export_tzf3(tzf_path, final_sd, cfg_json, tokens, f"{mode_name}_enc")
    out_jsonl = VAR_DIR / f"{mode_name}_results.jsonl"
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
    print(f"HELD-OUT LIBRISPEECH ({mode_name}): WER={m['wer_pct']:.2f}% CER={m['cer_pct']:.2f}% ({m['err_words']}/{m['total_words']})")
    # Also save QAT checkpoint weights for PQTA01 export!
    st.save_file({k: v.cpu() for k, v in final_sd.items() if not k.startswith("eou_head.")}, str(VAR_DIR / f"{mode_name}_dequant.safetensors"))
    tzf_path.unlink(missing_ok=True)
    return m


def main():
    cfg_json = json.loads((CKPT_DIR / "config.json").read_text())
    tokens = json.loads((CKPT_DIR / "tokens.json").read_text())
    f32_sd = st.load_file(str(CKPT_DIR / "model.safetensors"))
    manifest = json.loads((EVAL_DIR / "librispeech/manifest.json").read_text())
    refs = {Path(x["wav"]).name: x["text"] for x in manifest}

    samples = load_minds14_fbanks(per_lang=80, max_sec=8.0)
    print(f"Loaded {len(samples)} PolyAI/minds14 calibration clips (en/es/it/pt)")

    results = {}
    results["phoenix_2p_qat_g64_enc"] = run_qat("phoenix_2p_qat_g64_enc", "enc", 2, 64, 200, 1.5e-4, samples, cfg_json, f32_sd, tokens, refs)
    results["spqt_1p_qat_g64_ff"] = run_qat("spqt_1p_qat_g64_ff", "ff_only", 1, 64, 200, 1.5e-4, samples, cfg_json, f32_sd, tokens, refs)
    results["spqt_1p_qat_g64_enc"] = run_qat("spqt_1p_qat_g64_enc", "enc", 1, 64, 300, 2.0e-4, samples, cfg_json, f32_sd, tokens, refs)
    (EVAL_DIR / "qat_wer_results.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
