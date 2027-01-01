"""对同一份音频跑单个 ASR 模型，输出逐块转录 + 速度/显存指标。

用法（两个模型各自用独立 venv，避免 transformers 版本冲突）：
  .venv-gpu/Scripts/python.exe    scripts/run_asr.py --model qwen   --audio samples/short.wav
  .venv-cohere/Scripts/python.exe scripts/run_asr.py --model cohere --audio samples/short.wav

--limit 只跑前 N 秒，便于小规模验证。
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from asr_common import SAMPLE_RATE, load_wav, save_json, slice_audio, split_by_silence
from config import cohere_dir, qwen_dir

QWEN_DIR = str(qwen_dir())
COHERE_DIR = str(cohere_dir())


def run_qwen(chunks: list[np.ndarray], batch_size: int, language: str, context: str = ""):
    from qwen_asr import Qwen3ASRModel

    t0 = time.perf_counter()
    model = Qwen3ASRModel.from_pretrained(
        QWEN_DIR,
        dtype=torch.bfloat16,
        device_map="cuda",
        max_inference_batch_size=batch_size,
    )
    load_sec = time.perf_counter() - t0

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    results = model.transcribe(
        [(c, SAMPLE_RATE) for c in chunks],
        context=context or "",
        language=[language] * len(chunks),
    )
    torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t1
    texts = [r.text.strip() for r in results]
    return texts, load_sec, infer_sec


def run_cohere(chunks: list[np.ndarray], batch_size: int, language: str):
    import transformers
    from transformers import AutoProcessor

    t0 = time.perf_counter()
    processor = AutoProcessor.from_pretrained(COHERE_DIR)
    model = transformers.CohereAsrV2ForConditionalGeneration.from_pretrained(
        COHERE_DIR, dtype=torch.bfloat16, device_map="cuda", use_kernels=False
    )
    model.eval()
    load_sec = time.perf_counter() - t0

    texts: list[str] = []
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        inputs = processor.apply_transcription_request(
            audio=batch,
            language=[language] * len(batch),
            transcript_mode="verbatim",
        )
        inputs = inputs.to(model.device, dtype=model.dtype)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        texts.extend(t.strip() for t in processor.batch_decode(out, skip_special_tokens=True))
        print(f"\r[cohere] {min(i + batch_size, len(chunks))}/{len(chunks)} 块", end="", flush=True)
    torch.cuda.synchronize()
    infer_sec = time.perf_counter() - t1
    print()
    return texts, load_sec, infer_sec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["qwen", "cohere"], required=True)
    ap.add_argument("--audio", required=True)
    ap.add_argument("--language", default="Chinese", help="Qwen 用全名 Chinese；Cohere 用 ISO 码 zh")
    ap.add_argument("--cohere-language", default="zh")
    ap.add_argument("--limit", type=float, default=0.0, help="只处理前 N 秒")
    ap.add_argument("--context", default="", help="仅 Qwen：领域与术语提示，可明显改善专名识别")
    ap.add_argument("--max-chunk", type=float, default=28.0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()

    audio = load_wav(args.audio)
    duration = len(audio) / SAMPLE_RATE
    if args.limit:
        audio = audio[: int(args.limit * SAMPLE_RATE)]
        duration = len(audio) / SAMPLE_RATE

    spans = split_by_silence(audio, max_len=args.max_chunk)
    chunks = [slice_audio(audio, s, e) for s, e in spans]

    if args.model == "qwen":
        texts, load_sec, infer_sec = run_qwen(chunks, args.batch_size, args.language, args.context)
    else:
        texts, load_sec, infer_sec = run_cohere(chunks, args.batch_size, args.cohere_language)

    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    result = {
        "model": args.model,
        "audio": str(args.audio),
        "audio_duration_sec": round(duration, 2),
        "chunks": len(chunks),
        "batch_size": args.batch_size,
        "load_sec": round(load_sec, 2),
        "infer_sec": round(infer_sec, 2),
        "rtf": round(infer_sec / duration, 4) if duration else None,
        "speedup_x": round(duration / infer_sec, 2) if infer_sec else None,
        "peak_vram_gb": round(peak_gb, 2),
        "segments": [
            {"i": i, "t0": round(s, 2), "t1": round(e, 2), "text": t}
            for i, ((s, e), t) in enumerate(zip(spans, texts))
        ],
    }

    stem = Path(args.audio).stem
    tag = f"{args.model}_{stem}" + (f"_head{int(args.limit)}s" if args.limit else "")
    outdir = Path(args.out)
    save_json(outdir / f"{tag}.json", result)
    (outdir / f"{tag}.txt").write_text("".join(s["text"] for s in result["segments"]), encoding="utf-8")
    print(
        f"[{args.model}] 音频 {duration:.1f}s / 推理 {infer_sec:.1f}s / RTF {result['rtf']} / "
        f"加速 {result['speedup_x']}x / 峰值显存 {peak_gb:.2f}GB / 加载 {load_sec:.0f}s → {outdir / (tag + '.json')}"
    )


if __name__ == "__main__":
    main()
