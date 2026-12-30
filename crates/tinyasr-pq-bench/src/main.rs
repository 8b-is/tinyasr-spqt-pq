use std::env;
use std::fs;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use tinyasr_pq_augment::{
    FRAME_SAMPLES, PqAcousticPipeline, PqtaArchive, PqtaPayload, decode_f32_bits_to_i16_pcm,
    encode_i16_pcm_to_f32_bits,
};

fn read_wav_i16(path: &Path) -> Result<(u32, Vec<i16>), String> {
    let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(format!("not a RIFF/WAVE file: {}", path.display()));
    }
    let mut pos = 12usize;
    let mut sr = 16_000u32;
    let mut ch = 1u16;
    let mut bps = 16u16;
    let mut fmt = 1u16;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let sz = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        pos += 8;
        let end = (pos + sz).min(bytes.len());
        if id == b"fmt " && sz >= 16 {
            fmt = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
            ch = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]).max(1);
            sr = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap());
            bps = u16::from_le_bytes([bytes[pos + 14], bytes[pos + 15]]);
        } else if id == b"data" {
            data = Some(&bytes[pos..end]);
            break;
        }
        pos = end + (sz & 1);
    }
    let raw = data.ok_or_else(|| format!("missing data chunk: {}", path.display()))?;
    if fmt != 1 || bps != 16 {
        return Err(format!("unsupported fmt={fmt} bps={bps}"));
    }
    let fb = 2 * ch as usize;
    let n = raw.len() / fb;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut acc = 0i32;
        for c in 0..ch as usize {
            let off = i * fb + c * 2;
            acc += i16::from_le_bytes([raw[off], raw[off + 1]]) as i32;
        }
        out.push((acc / ch as i32).clamp(-32_768, 32_767) as i16);
    }
    Ok((sr, out))
}

fn i16_to_f32_vec(pcm: &[i16]) -> Vec<f32> {
    pcm.iter()
        .map(|&s| f32::from_bits(encode_i16_pcm_to_f32_bits(s)))
        .collect()
}

fn f32_to_i16_vec(pcm: &[f32]) -> Vec<i16> {
    pcm.iter()
        .map(|&x| decode_f32_bits_to_i16_pcm(x.to_bits()))
        .collect()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn decode_transcription(
    models: &tinyasr::Models,
    lang: &str,
    beam: usize,
    pcm_f32: &[f32],
) -> Result<Vec<tinyasr::Word>, String> {
    let mut tr = tinyasr::Transcription::new(models, lang, beam)?;
    tr.push(pcm_f32);
    tr.finish();
    let mut words = Vec::new();
    for piece in tr {
        words.extend(piece);
    }
    Ok(words)
}

fn join_words(words: &[tinyasr::Word]) -> String {
    let mut text = String::new();
    for w in words {
        if !text.is_empty() && !w.join {
            text.push(' ');
        }
        text.push_str(&w.text);
    }
    text
}

fn build_mixed_stream(list_path: &Path, silence_gap_s: usize) -> Result<(Vec<i16>, usize), Box<dyn std::error::Error>> {
    let content = fs::read_to_string(list_path)?;
    let mut stream_i16: Vec<i16> = Vec::new();
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut append_room_noise = |buf: &mut Vec<i16>, n_samples: usize| {
        for _ in 0..n_samples {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            buf.push(((rng & 31) as i16) - 15);
        }
    };
    let gap_samples = silence_gap_s * 16_000;
    let mut speech_samples = 0usize;
    for line in content.lines() {
        let wav = line.trim();
        if wav.is_empty() {
            continue;
        }
        append_room_noise(&mut stream_i16, gap_samples);
        let (sr, pcm) = read_wav_i16(Path::new(wav))?;
        if sr != 16_000 {
            return Err(format!("expected 16kHz wav, got {sr}").into());
        }
        speech_samples += pcm.len();
        stream_i16.extend_from_slice(&pcm);
    }
    append_room_noise(&mut stream_i16, gap_samples);
    Ok((stream_i16, speech_samples))
}

fn pq_gate_segments(stream_i16: &[i16], hangover_frames: u16) -> (Vec<(usize, usize)>, usize, f64) {
    let mut pipe = PqAcousticPipeline::new(hangover_frames);
    let t0 = Instant::now();
    let (mask, _) = pipe.analyze_window(stream_i16);
    let vad_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let mut keep = vec![false; mask.len()];
    for (i, &g) in mask.iter().enumerate() {
        if g {
            for slot in &mut keep[i.saturating_sub(12)..=i] {
                *slot = true;
            }
        }
    }
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut cs: Option<usize> = None;
    for (i, &k) in keep.iter().enumerate() {
        match (cs, k) {
            (None, true) => cs = Some(i),
            (Some(s), false) => {
                segs.push((s, i));
                cs = None;
            }
            _ => {}
        }
    }
    if let Some(s) = cs {
        segs.push((s, keep.len()));
    }
    let active_frames = keep.iter().filter(|&&b| b).count();
    (segs, active_frames, vad_ms)
}

fn build_tzf3_from_pqta(template_tzf: &[u8], arch: &PqtaArchive) -> Result<Vec<u8>, String> {
    if template_tzf.len() < 8 || &template_tzf[0..4] != b"TZF3" {
        return Err("template must be TZF3".into());
    }
    let mut pos = 4usize;
    let take_u16 = |b: &[u8], p: &mut usize| -> Result<usize, String> {
        if *p + 2 > b.len() { return Err("eof u16".into()); }
        let v = u16::from_le_bytes([b[*p], b[*p + 1]]) as usize;
        *p += 2;
        Ok(v)
    };
    let take_u32 = |b: &[u8], p: &mut usize| -> Result<usize, String> {
        if *p + 4 > b.len() { return Err("eof u32".into()); }
        let v = u32::from_le_bytes([b[*p], b[*p + 1], b[*p + 2], b[*p + 3]]) as usize;
        *p += 4;
        Ok(v)
    };
    // Skip cfg
    let n_cfg = take_u32(template_tzf, &mut pos)?;
    for _ in 0..n_cfg {
        let klen = take_u16(template_tzf, &mut pos)?;
        pos += klen + 4;
    }
    // Skip text
    let n_text = take_u32(template_tzf, &mut pos)?;
    for _ in 0..n_text {
        let klen = take_u16(template_tzf, &mut pos)?;
        pos += klen;
        let vlen = take_u16(template_tzf, &mut pos)?;
        pos += vlen;
    }
    let header_end = pos;
    // Skip tensors in template to locate tokens table
    let n_tens = take_u32(template_tzf, &mut pos)?;
    for _ in 0..n_tens {
        let klen = take_u16(template_tzf, &mut pos)?;
        pos += klen;
        let kind = template_tzf[pos];
        let ndim = template_tzf[pos + 1] as usize;
        pos += 2;
        let mut numel = 1usize;
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            let d = take_u32(template_tzf, &mut pos)?;
            numel *= d;
            dims.push(d);
        }
        if kind == 0 {
            pos += (4 - (pos % 4)) % 4;
            pos += numel * 4;
        } else {
            let bits = template_tzf[pos] as usize;
            let group = take_u32(template_tzf, &mut (pos + 1))?;
            let st = template_tzf[pos + 5];
            pos += 6;
            let rows = dims[0];
            let cols = numel / rows;
            let padded = cols.div_ceil(group) * group;
            pos += (4 - (pos % 4)) % 4;
            pos += (rows * padded * bits).div_ceil(8);
            pos += (4 - (pos % 4)) % 4;
            pos += (rows * padded / group) * (if st != 0 { 2 } else { 4 });
        }
    }
    let tokens_tail = &template_tzf[pos..];

    let mut out = Vec::with_capacity(270 * 1024 * 1024);
    out.extend_from_slice(&template_tzf[..header_end]);
    out.extend_from_slice(&(arch.tensors.len() as u32).to_le_bytes());
    for t in &arch.tensors {
        let nb = t.name.as_bytes();
        out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
        out.extend_from_slice(nb);
        out.push(0); // kind = f32
        out.push(t.dims.len() as u8);
        for &d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        while !out.len().is_multiple_of(4) {
            out.push(0);
        }
        for bits in t.dequantize_f32_bits() {
            out.extend_from_slice(&bits.to_le_bytes());
        }
    }
    out.extend_from_slice(tokens_tail);
    Ok(out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Modes: transcribe | list | annotate | vad-compare | verify-pqta | pqta-eval");
        std::process::exit(2);
    }
    let mode = args[1].as_str();

    if mode == "pqta-eval" {
        let pqta_path = Path::new(&args[2]);
        let tpl_tzf_path = Path::new(&args[3]);
        let vad_path = Path::new(&args[4]);
        let lang = &args[5];
        let beam: usize = args[6].parse()?;
        let threads: usize = args[7].parse()?;
        let list_path = Path::new(&args[8]);
        let out_path = Path::new(&args[9]);

        let t0 = Instant::now();
        let pqta_bytes = fs::read(pqta_path)?;
        let arch = PqtaArchive::decode(&pqta_bytes).map_err(|e| format!("pqta decode: {e}"))?;
        let parse_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let tpl_bytes = fs::read(tpl_tzf_path)?;
        let tzf_bytes = build_tzf3_from_pqta(&tpl_bytes, &arch).map_err(|e| format!("build tzf3: {e}"))?;
        let deq_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let vad_bytes = fs::read(vad_path)?;
        let mut models = tinyasr::Models::load(tinyasr::Files { asr: &tzf_bytes, vad: &vad_bytes })
            .map_err(|e| format!("load failed: {e}"))?;
        if threads > 1 {
            models.set_threads(threads);
        }
        eprintln!(
            "Loaded PQTA01 {} ({} bytes, parse={parse_ms:.1}ms, zero-float dequant={deq_ms:.1}ms)",
            pqta_path.display(),
            pqta_bytes.len()
        );
        let content = fs::read_to_string(list_path)?;
        let mut out = BufWriter::new(fs::File::create(out_path)?);
        for line in content.lines() {
            let wav = line.trim();
            if wav.is_empty() { continue; }
            let (sr, pcm_i16) = read_wav_i16(Path::new(wav))?;
            if sr != 16_000 { return Err(format!("expected 16kHz wav, got {sr}").into()); }
            let pcm_f32 = i16_to_f32_vec(&pcm_i16);
            let dur = pcm_i16.len() as f64 / 16_000.0;
            let td = Instant::now();
            let words = decode_transcription(&models, lang, beam, &pcm_f32)?;
            let dt = td.elapsed().as_secs_f64();
            let text = join_words(&words);
            writeln!(
                out,
                "{{\"wav\":{},\"dur_s\":{:.3},\"decode_ms\":{:.2},\"rtf\":{:.5},\"text\":{}}}",
                json_escape(wav), dur, dt * 1000.0, dt / dur.max(1e-6), json_escape(&text)
            )?;
        }
        out.flush()?;
        return Ok(());
    }

    if mode == "verify-pqta" {
        let pqta_path = Path::new(&args[2]);
        let t0 = Instant::now();
        let bytes = fs::read(pqta_path)?;
        let arch = PqtaArchive::decode(&bytes).map_err(|e| format!("decode pqta: {e}"))?;
        let parse_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let t1 = Instant::now();
        let mut total_elems = 0usize;
        let mut spqt_tensors = 0usize;
        let mut p1_tensors = 0usize;
        let mut p2_tensors = 0usize;
        for t in &arch.tensors {
            total_elems += t.numel();
            if let PqtaPayload::SpqtQ24 { planes, .. } = &t.payload {
                spqt_tensors += 1;
                if planes.len() == 1 {
                    p1_tensors += 1;
                } else {
                    p2_tensors += 1;
                }
                let bits = t.dequantize_f32_bits();
                assert_eq!(bits.len(), t.numel());
            }
        }
        let deq_ms = t1.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{{\"file\":{},\"bytes\":{},\"mode\":{},\"tensors\":{},\"spqt_tensors\":{},\"p1\":{},\"p2\":{},\"elems\":{},\"crc_verify_parse_ms\":{:.2},\"zero_float_dequant_ms\":{:.2}}}",
            json_escape(&pqta_path.display().to_string()),
            bytes.len(),
            arch.mode as u8,
            arch.tensors.len(),
            spqt_tensors,
            p1_tensors,
            p2_tensors,
            total_elems,
            parse_ms,
            deq_ms
        );
        return Ok(());
    }

    let asr_path = Path::new(&args[2]);
    let vad_path = Path::new(&args[3]);
    let lang = &args[4];
    let beam: usize = args[5].parse()?;
    let threads: usize = args[6].parse()?;

    let mut models =
        tinyasr::Models::load_file(asr_path, vad_path).map_err(|e| format!("load failed: {e}"))?;
    if threads > 1 {
        models.set_threads(threads);
    }

    if mode == "transcribe" {
        for wav in &args[7..] {
            let (sr, pcm_i16) = read_wav_i16(Path::new(wav))?;
            if sr != 16_000 {
                return Err(format!("expected 16kHz wav, got {sr}").into());
            }
            let pcm_f32 = i16_to_f32_vec(&pcm_i16);
            let dur = pcm_i16.len() as f64 / 16_000.0;
            let t0 = Instant::now();
            let words = decode_transcription(&models, lang, beam, &pcm_f32)?;
            let dt = t0.elapsed().as_secs_f64();
            let text = join_words(&words);
            println!(
                "{{\"wav\":{},\"dur_s\":{:.3},\"decode_ms\":{:.2},\"rtf\":{:.5},\"text\":{}}}",
                json_escape(wav), dur, dt * 1000.0, dt / dur.max(1e-6), json_escape(&text)
            );
        }
    } else if mode == "list" {
        let list_path = Path::new(&args[7]);
        let out_path = Path::new(&args[8]);
        let content = fs::read_to_string(list_path)?;
        let mut out = BufWriter::new(fs::File::create(out_path)?);
        for line in content.lines() {
            let wav = line.trim();
            if wav.is_empty() {
                continue;
            }
            let (sr, pcm_i16) = read_wav_i16(Path::new(wav))?;
            if sr != 16_000 {
                return Err(format!("expected 16kHz wav, got {sr}").into());
            }
            let pcm_f32 = i16_to_f32_vec(&pcm_i16);
            let dur = pcm_i16.len() as f64 / 16_000.0;
            let t0 = Instant::now();
            let words = decode_transcription(&models, lang, beam, &pcm_f32)?;
            let dt = t0.elapsed().as_secs_f64();
            let text = join_words(&words);
            writeln!(
                out,
                "{{\"wav\":{},\"dur_s\":{:.3},\"decode_ms\":{:.2},\"rtf\":{:.5},\"text\":{}}}",
                json_escape(wav), dur, dt * 1000.0, dt / dur.max(1e-6), json_escape(&text)
            )?;
        }
        out.flush()?;
    } else if mode == "annotate" {
        for wav in &args[7..] {
            let (sr, pcm_i16) = read_wav_i16(Path::new(wav))?;
            if sr != 16_000 {
                return Err(format!("expected 16kHz wav, got {sr}").into());
            }
            let pcm_f32 = i16_to_f32_vec(&pcm_i16);
            let mut pipe = PqAcousticPipeline::new(20);
            let t_pq = Instant::now();
            let (gate_mask, seg_prosody) = pipe.analyze_window(&pcm_i16);
            let pq_us = t_pq.elapsed().as_secs_f64() * 1e6;
            let active = gate_mask.iter().filter(|&&b| b).count();
            let total = gate_mask.len().max(1);
            let words = decode_transcription(&models, lang, beam, &pcm_f32)?;
            let text = join_words(&words);

            let mut word_tags = Vec::new();
            for w in &words {
                let s_idx = ((w.start.max(0.0) * 16_000.0) as usize).min(pcm_i16.len());
                let e_idx = ((w.end.max(w.start) * 16_000.0) as usize).clamp(s_idx, pcm_i16.len());
                let slice = if e_idx.saturating_sub(s_idx) >= FRAME_SAMPLES {
                    &pcm_i16[s_idx..e_idx]
                } else {
                    let end = (s_idx + FRAME_SAMPLES).min(pcm_i16.len());
                    &pcm_i16[end.saturating_sub(FRAME_SAMPLES)..end]
                };
                let mut wp = PqAcousticPipeline::new(8);
                let (_, p) = wp.analyze_window(slice);
                word_tags.push(format!(
                    "{{\"word\":{},\"start\":{:.2},\"end\":{:.2},\"pitch_hz\":{},\"warmth_q12\":{},\"centroid_hz\":{},\"rms_q15\":{},\"qt\":{}}}",
                    json_escape(&w.text), w.start, w.end, p.pitch_hz, p.warmth_q12, p.centroid_hz, p.rms_q15, json_escape(&p.emotion.hex)
                ));
            }
            println!(
                "{{\"wav\":{},\"dur_s\":{:.3},\"pq_analyze_us\":{:.1},\"pq_active_frames\":{},\"pq_total_frames\":{},\"pitch_hz\":{},\"warmth_q12\":{},\"centroid_hz\":{},\"rms_q15\":{},\"salience_permille\":{},\"noise_class\":{},\"qt\":{},\"text\":{},\"words\":[{}]}}",
                json_escape(wav),
                pcm_i16.len() as f64 / 16_000.0,
                pq_us,
                active,
                total,
                seg_prosody.pitch_hz,
                seg_prosody.warmth_q12,
                seg_prosody.centroid_hz,
                seg_prosody.rms_q15,
                seg_prosody.salience_permille,
                json_escape(seg_prosody.noise_class.label()),
                json_escape(&seg_prosody.emotion.hex),
                json_escape(&text),
                word_tags.join(",")
            );
        }
    } else if mode == "vad-compare" {
        let list_path = Path::new(&args[7]);
        let silence_gap_s: usize = args[8].parse()?;
        let (stream_i16, speech_samples) = build_mixed_stream(list_path, silence_gap_s)?;
        let stream_f32 = i16_to_f32_vec(&stream_i16);
        let dur_s = stream_i16.len() as f64 / 16_000.0;

        let vad_bytes = fs::read(vad_path)?;
        let silero = tinyasr::Vad::from_onnx(&vad_bytes).map_err(|e| format!("vad: {e}"))?;
        let mut vst = tinyasr::VadState::new();
        let t_sil = Instant::now();
        let mut sil_speech_chunks = 0usize;
        let mut sil_total_chunks = 0usize;
        for chunk in stream_f32.as_chunks::<512>().0 {
            let p = silero.chunk(&mut vst, chunk);
            if p > 0.5 {
                sil_speech_chunks += 1;
            }
            sil_total_chunks += 1;
        }
        let silero_ms = t_sil.elapsed().as_secs_f64() * 1000.0;

        let (segs, pq_active, pq_ms) = pq_gate_segments(&stream_i16, 64);

        let pebble_sil_max = args
            .get(9)
            .map(Path::new)
            .and_then(|p| read_wav_i16(p).ok())
            .map(|(_, pebble_i16)| {
                let pebble_f32 = i16_to_f32_vec(&pebble_i16);
                let mut pvst = tinyasr::VadState::new();
                let mut max_p = 0.0f32;
                for chunk in pebble_f32.as_chunks::<512>().0 {
                    max_p = max_p.max(silero.chunk(&mut pvst, chunk));
                }
                max_p
            });

        let t_e2e_base = Instant::now();
        let base_words = decode_transcription(&models, lang, beam, &stream_f32)?;
        let e2e_base_ms = t_e2e_base.elapsed().as_secs_f64() * 1000.0;

        let t_e2e_pq = Instant::now();
        let (segs2, _, _) = pq_gate_segments(&stream_i16, 64);
        let mut pq_words = Vec::new();
        let mut silero_chunks_after_gate = 0usize;
        for (sf, ef) in &segs2 {
            let s_samp = sf * FRAME_SAMPLES;
            let e_samp = (ef * FRAME_SAMPLES).min(stream_f32.len());
            let mut seg = stream_f32[s_samp..e_samp].to_vec();
            seg.resize(seg.len() + 6_400, 0.0);
            silero_chunks_after_gate += seg.len() / 512;
            pq_words.extend(decode_transcription(&models, lang, beam, &seg)?);
        }
        let e2e_pq_ms = t_e2e_pq.elapsed().as_secs_f64() * 1000.0;
        let _ = f32_to_i16_vec(&[]);

        let peb_json = match pebble_sil_max {
            Some(v) => format!("{v:.4}"),
            None => "null".to_string(),
        };
        println!(
            "{{\n  \"total_audio_s\": {:.3},\n  \"speech_audio_s\": {:.3},\n  \"silence_pct\": {:.2},\n  \"silero_vad_only_ms\": {:.2},\n  \"pq_vad_only_ms\": {:.2},\n  \"vad_stage_speedup_x\": {:.2},\n  \"silero_chunks_ungated\": {},\n  \"silero_chunks_after_pq_gate\": {},\n  \"silero_chunk_skip_pct\": {:.2},\n  \"silero_active_chunks\": {},\n  \"pq_vad_active_frames\": {},\n  \"pq_vad_total_frames\": {},\n  \"segments_woken\": {},\n  \"e2e_ungated_ms\": {:.2},\n  \"e2e_pq_gated_ms\": {:.2},\n  \"e2e_speedup_x\": {:.3},\n  \"baseline_words\": {},\n  \"pq_gated_words\": {},\n  \"probe_wav_silero_max_prob\": {}\n}}",
            dur_s,
            speech_samples as f64 / 16_000.0,
            100.0 * (1.0 - (speech_samples as f64 / stream_i16.len() as f64)),
            silero_ms,
            pq_ms,
            silero_ms / pq_ms.max(0.001),
            sil_total_chunks,
            silero_chunks_after_gate,
            100.0 * (1.0 - (silero_chunks_after_gate as f64 / sil_total_chunks.max(1) as f64)),
            sil_speech_chunks,
            pq_active,
            stream_i16.len() / FRAME_SAMPLES,
            segs.len(),
            e2e_base_ms,
            e2e_pq_ms,
            e2e_base_ms / e2e_pq_ms.max(0.001),
            base_words.len(),
            pq_words.len(),
            peb_json
        );
    } else {
        return Err(format!("unknown mode: {mode}").into());
    }
    Ok(())
}
