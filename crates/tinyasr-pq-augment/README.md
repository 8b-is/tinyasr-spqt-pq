# `tinyasr-pq-augment`

Pure-Rust, zero-float (`#![no_std]`, `#![forbid(unsafe_code)]`, `#![deny(clippy::float_arithmetic)]`) runtime augmentation crate for [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) (`dkaraush/tinyasr`, Apache-2.0).

- **Source Code:** [git.8s.is/8b-is/tinyasr-spqt-pq](https://git.8s.is/8b-is/tinyasr-spqt-pq) · [github.com/8b-is/tinyasr-spqt-pq](https://github.com/8b-is/tinyasr-spqt-pq)
- **Model Weights (`.pqta.gz`):** [huggingface.co/eightb/tinyasr-spqt-pq](https://huggingface.co/eightb/tinyasr-spqt-pq)

## Modules

- `ear` (`EarAnalyzer`, `< 256 B`): 16 kHz DC-blocked integer RMS, AMDF pitch (`75..=320 Hz`), centroid, warmth (`Q12`), and adaptive noise floor.
- `acoustic` (`NoiseDetector`, `MarineSalience`, `QuantTern`, `PqAcousticPipeline`): zero-float `PQ-VAD` pre-gate (`256`-sample / `16 ms` frames) and exact `p/q` Valence-Arousal-Dominance `qt:xx` ternary emotion channel.
- `spqt` (`SPQT_LUT`, `pack243`, `unpack243`, `unpack_base243_mulhi16`, `dot5_base243_i64`, `quantize_group_lloyd_max_q24`): Base-243 5-trit/byte (`1.60 bpw`) codec + pure-integer IEEE-754 `u32` bit conversions (`decode_f32_bits_to_q24`, `encode_q24_to_f32_bits`, `decode_f32_bits_to_i16_pcm`, `encode_i16_pcm_to_f32_bits`).
- `fracture` (`audit_weight_fracture_q24`): heavy-tailed outlier fracture auditor deciding 1-plane vs 2-plane residual quantization.
- `pqta` (`PqtaArchive`, `PQTA01`): CRC32-verified container format storing `1P-SPQT` (`1.60 bpw`), `2P-Phoenix-2` (`3.20 bpw`), `Int8PerRowQ24`, and `RawF32Bits` tensors with `0..=242` Base-243 conformance validation.

## Capsule Provenance (`g8t.lock.toml`)

Leaf integer primitives match hardware-verified capsules on [`g8t.is`](https://g8t.is):
- `crc32` (`075e67d06ade2f4d8c620e43d169fa82`)
- `unpack_5_trits_base243` (`07eff900be763765380dc889fd524985`, exhaustively checked 256/256)
- `pack_5_trits_base243` (`a32f837266521437c9a5ea6b9e1a0890`)
- `mlxquant_tqir_base243_dot5_i64` (`ee7844d114d4b9bfc430118144c64ead`)
- `fast_isqrt_u32` (`528f05555b124561d585ae9cb9351587`)
- `log2_q5_u64` (`2da3790ba6a364d2e18ed496729c339c`)

## License

Apache-2.0 — preserving upstream attribution to `TelegramMessenger/TinyASR` and `dkaraush/tinyasr`.
