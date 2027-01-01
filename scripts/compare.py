"""对比两个模型在同一份音频上的逐块转录，产出分歧报告。

用法：
  python scripts/compare.py out/qwen_xxx.json out/cohere_xxx.json

产出：
  out/compare_<sample>.md    人读报告（含分歧片段原文对照）
  out/compare_<sample>.json  机器可读（后续喂给外部 LLM 仲裁用）
"""
from __future__ import annotations

import argparse
import difflib
import json
from pathlib import Path

from asr_common import normalize, save_json


def diff_one(a: str, b: str) -> tuple[float, list[dict]]:
    """返回 (相似度 0~1, 差异块列表)。字符级对齐，中文按字处理。"""
    na, nb = normalize(a), normalize(b)
    if not na and not nb:
        return 1.0, []
    sm = difflib.SequenceMatcher(a=na, b=nb, autojunk=False)
    diffs = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        diffs.append({"op": tag, "a": na[i1:i2], "b": nb[j1:j2], "pos": i1})
    return sm.ratio(), diffs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_a")
    ap.add_argument("json_b")
    ap.add_argument("--out", default="out")
    ap.add_argument("--min-ratio", type=float, default=0.90, help="相似度低于此值算可疑块")
    args = ap.parse_args()

    a = json.loads(Path(args.json_a).read_text(encoding="utf-8"))
    b = json.loads(Path(args.json_b).read_text(encoding="utf-8"))
    sa, sb = a["segments"], b["segments"]
    if len(sa) != len(sb):
        raise SystemExit(f"块数不一致：{a['model']}={len(sa)} vs {b['model']}={len(sb)}（音频或切块参数不同）")

    rows = []
    total_chars = 0
    same_chars = 0
    for x, y in zip(sa, sb):
        ratio, diffs = diff_one(x["text"], y["text"])
        n = max(len(normalize(x["text"])), 1)
        total_chars += n
        same_chars += ratio * n
        rows.append({**x, f"{b['model']}_text": y["text"], "ratio": round(ratio, 4), "diffs": diffs})
    overall = same_chars / total_chars if total_chars else 0.0
    suspicious = [r for r in rows if r["ratio"] < args.min_ratio]
    b_model_text = f"{b['model']}_text"

    stem = Path(args.json_a).stem.replace(f"{a['model']}_", "")
    tag = f"compare_{stem}"
    outdir = Path(args.out)

    save_json(
        outdir / f"{tag}.json",
        {
            "audio": a["audio"],
            "audio_duration_sec": a["audio_duration_sec"],
            "model_a": a["model"],
            "model_b": b["model"],
            "stats": {
                "chunks": len(rows),
                "char_agreement": round(overall, 4),
                "suspicious_chunks": len(suspicious),
                "a": {k: a[k] for k in ("infer_sec", "rtf", "speedup_x", "peak_vram_gb")},
                "b": {k: b[k] for k in ("infer_sec", "rtf", "speedup_x", "peak_vram_gb")},
            },
            "chunks": [
                {
                    "i": r["i"],
                    "t0": r["t0"],
                    "t1": r["t1"],
                    "ratio": r["ratio"],
                    "texts": {a["model"]: r["text"], b["model"]: r[f"{b['model']}_text"]},
                    "diffs": r["diffs"],
                }
                for r in (suspicious or rows)
            ],
        },
    )

    md = [
        f"# 双模型转录对比：{Path(a['audio']).name}",
        "",
        f"- 音频时长：{a['audio_duration_sec']} 秒，切块 {len(rows)} 块（≤{int(a['batch_size'])} 块/批）",
        f"- 模型 A：**{a['model']}** — 推理 {a['infer_sec']}s，RTF {a['rtf']}，加速 {a['speedup_x']}x，峰值显存 {a['peak_vram_gb']}GB",
        f"- 模型 B：**{b['model']}** — 推理 {b['infer_sec']}s，RTF {b['rtf']}，加速 {b['speedup_x']}x，峰值显存 {b['peak_vram_gb']}GB",
        f"- 字符级一致率：**{overall*100:.2f}%**（归一化去标点后）",
        f"- 一致率低于 {int(args.min_ratio*100)}% 的可疑块：**{len(suspicious)}** / {len(rows)}",
        "",
        "## 差异最大的 10 块",
        "",
    ]
    for r in sorted(rows, key=lambda r: r["ratio"])[:10]:
        md.append(f"### [{r['i']}] {r['t0']}–{r['t1']}s · 一致率 {r['ratio']*100:.1f}%")
        md.append("")
        md.append(f"- **{a['model']}**：{r['text']}")
        md.append(f"- **{b['model']}**：{r[b_model_text]}")
        if r["diffs"]:
            pairs = "；".join(
                f"`{d['a'] or '∅'}` → `{d['b'] or '∅'}`" for d in r["diffs"][:8]
            )
            md.append(f"- 差异：{pairs}")
        md.append("")

    (outdir / f"{tag}.md").write_text("\n".join(md), encoding="utf-8")
    print(f"字符一致率 {overall*100:.2f}%，可疑块 {len(suspicious)}/{len(rows)}")
    print(f"报告：{outdir / (tag + '.md')}")


if __name__ == "__main__":
    main()
