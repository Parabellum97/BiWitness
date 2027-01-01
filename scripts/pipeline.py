"""端到端管线：下载 → 双模型 ASR → 对齐仲裁 → 转录/总结 Markdown。

用法：
  python scripts/pipeline.py BV1CTbf6CEGu BV1f71RzEEKw BV1z7ss6NEdh
  python scripts/pipeline.py BV1xxx --limit-sec 300 --no-summary
  python scripts/pipeline.py BV1xxx --keep-audio success --max-cache-gb 20

产出：
  output/<id>/transcript.md    定稿转录（带 [mm:ss]）
  output/<id>/arbitration.md   两份转录的分歧与处理结果
  output/<id>/summary.md       LLM 分层总结
  output/<id>/meta.json        耗时/用量/统计
  output/index.md              总索引

音频缓存：cache/audio/<id>.wav，命中即复用；--keep-audio 控制任务结束后是否删除。
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"
WORK = ROOT / "work"  # 中间产物固定放项目内，不随 --out 变动
OUTPUT = ROOT / "output"
CACHE_AUDIO = ROOT / "cache" / "audio"

sys.path.insert(0, str(SCRIPTS))

from arbitrate import build_chunks  # noqa: E402
from arb_run import run_arbitration  # noqa: E402
from config import get as cfg_get, python_for  # noqa: E402
from llm_client import LlmClient  # noqa: E402
from summarize import mmss, paragraphs  # noqa: E402
import glossary  # noqa: E402

PY_QWEN = python_for("qwen")
PY_COHERE = python_for("cohere")
PY_MAIN = python_for("main")


def asr_env() -> dict:
    env = os.environ.copy()
    # 外层 IDE 会把 PYTHONHOME 指到 3.12，子进程是 3.13，继承过去会 SRE 模块不匹配
    for k in ("PYTHONHOME", "PYTHONSTARTUP"):
        env.pop(k, None)
    env["PYTHONPATH"] = str(SCRIPTS)
    env["USE_HUB_KERNELS"] = "0"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # 子进程的 stdlib 可能落在只读目录，把字节码缓存指到项目内，避免写系统目录失败
    env["PYTHONPYCACHEPREFIX"] = str(ROOT / "cache" / "pycache")
    return env


def run_asr(model: str, wav: Path, workdir: Path, limit: float = 0.0,
            context: str = "") -> tuple[dict, float]:
    """在各自 venv 里跑一个模型（版本冲突，只能分进程串行）。返回（结果, 进程墙钟秒）。"""
    py = PY_QWEN if model == "qwen" else PY_COHERE
    cmd = [str(py), str(SCRIPTS / "run_asr.py"), "--model", model,
           "--audio", str(wav), "--out", str(workdir)]
    if limit:
        cmd += ["--limit", str(limit)]
    if context and model == "qwen":
        cmd += ["--context", context]
    log = workdir / f"{model}.log"
    workdir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        proc = subprocess.run(cmd, env=asr_env(), stdout=fh, stderr=subprocess.STDOUT, cwd=str(ROOT))
    wall = time.perf_counter() - t0
    cand = sorted(workdir.glob(f"{model}_{wav.stem}*.json"))
    if proc.returncode != 0 or not cand:
        tail = log.read_text(encoding="utf-8", errors="replace")[-1500:]
        raise RuntimeError(f"{model} 推理失败（exit={proc.returncode}）：\n{tail}")
    return json.loads(cand[0].read_text(encoding="utf-8")), wall


def _segments(plans) -> list[dict]:
    return [{"t0": p.t0, "t1": p.t1, "text": p.a_text} for p in plans]


def write_transcript(path: Path, title: str, meta: dict, result, stats: dict) -> None:
    segs = [{"t0": c["t0"], "t1": c["t1"], "text": c["final"]} for c in result.chunks]
    lines = [
        f"# {title or meta['id']} · 转录",
        "",
        f"- 时长 {mmss(meta.get('duration_sec') or 0)}｜UP：{meta.get('uploader', '')}｜"
        f"发布：{meta.get('upload_date', '')}｜[原视频]({meta.get('webpage_url', '')})",
        f"- 引擎：Qwen3-ASR-1.7B（{stats['qwen']['speedup_x']}x 实时）+ Cohere Transcribe 2"
        f"（{stats['cohere']['speedup_x']}x 实时）；{stats['chunks']} 块，字符一致率 {stats['agreement']}%",
        f"- 仲裁：{stats['disputes']} 处分歧，采纳 {stats['accepted']} 处，"
        f"未解决 {stats['unresolved']} 处，护栏回退 {stats['guarded']} 处（详见 arbitration.md）",
        "",
        "## 正文",
        "",
    ]
    for p in paragraphs(segs):
        lines.append(f"**[{mmss(p['t0'])}]** {p['text']}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_arbitration(path: Path, title: str, result, stats: dict) -> None:
    dec = sorted(result.decisions, key=lambda d: d["t0"])
    subst = [d for d in dec if d["substantive"]]
    lines = [
        f"# {title} · 仲裁报告",
        "",
        f"- 分歧总数 {len(dec)}（实质 {len(subst)} / 琐碎 {len(dec) - len(subst)}）",
        f"- 采纳 B {stats['accepted'] - stats['x']} 处，采纳 X（两读法都错）{stats['x']} 处，"
        f"未解决 {stats['unresolved']} 处，重复护栏回退 {stats['guarded']} 处",
        f"- 字符一致率 {stats['agreement']}%，LLM 调用 {stats['llm']['calls']} 次，"
        f"重试 {stats['llm']['retries']} 次，prompt {stats['llm']['prompt_tokens']} tokens",
        "",
        "## 实质分歧",
        "",
        "| 时间 | Qwen(A) | Cohere(B) | 模型选择 | 实际采用 |",
        "|---|---|---|---|---|",
    ]
    for d in subst:
        used = d["used"] + (f"（{d['x_text']}）" if d["x_text"] else "")
        lines.append(f"| {mmss(d['t0'])} | {d['a'] or '∅'} | {d['b'] or '∅'} | {d['choice']} | {used} |")
    if not subst:
        lines.append("| - | - | - | - | - |")
    trivial = [d for d in dec if not d["substantive"]]
    if trivial:
        lines += ["", f"## 琐碎分歧（{len(trivial)} 处，未展示，均为虚词/单字差异）", ""]
        lines.append("、".join(f"{mmss(d['t0'])} {d['a'] or '∅'}/{d['b'] or '∅'}" for d in trivial[:40]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def process(target: str, args, client: LlmClient, gl: dict) -> dict:
    import download as dl

    url = dl.to_url(target)
    t_start = time.perf_counter()
    infos = dl.prepare([url], all_pages=args.all_pages, force=args.force,
                       max_cache_gb=args.max_cache_gb)
    if not infos:
        raise RuntimeError("下载失败")
    meta = infos[0]
    wav = CACHE_AUDIO / meta["wav"]
    ok = False
    try:
        rec = _process_audio(meta, wav, args, client, gl, t_start)
        ok = True
        return rec
    finally:
        # 缓存策略：always 一律保留；success 只在成功时保留；never 用完即删
        drop = args.keep_audio == "never" or (args.keep_audio == "success" and not ok)
        if drop:
            wav.unlink(missing_ok=True)
            print(f"  已删除音频缓存：{wav.name}")


def _process_audio(meta: dict, wav: Path, args, client: LlmClient, gl: dict, t_start: float) -> dict:
    job_id = meta["id"]
    workdir = WORK / job_id
    outdir = OUTPUT / job_id
    outdir.mkdir(parents=True, exist_ok=True)
    t_dl = time.perf_counter() - t_start

    ctx = glossary.asr_context(gl)
    stops: dict[str, dict] = {}
    walls: dict[str, float] = {}
    for model in ("qwen", "cohere"):
        print(f"  [{model}] 推理中…", flush=True)
        data, wall = run_asr(model, wav, workdir, args.limit_sec, ctx)
        stops[model] = data
        walls[model] = wall
        print(f"  [{model}] 推理 {data['infer_sec']}s（{data['speedup_x']}x 实时，"
              f"峰值显存 {data['peak_vram_gb']}GB），进程 {wall:.0f}s")
    t_asr = walls["qwen"] + walls["cohere"]

    segs_a, segs_b = stops["qwen"]["segments"], stops["cohere"]["segments"]
    if len(segs_a) != len(segs_b):
        raise RuntimeError(f"块数不一致：qwen {len(segs_a)} vs cohere {len(segs_b)}")
    plans = build_chunks(segs_a, segs_b)

    from compare import diff_one
    total = same = 0.0
    for p in plans:
        ratio, _ = diff_one(p.a_text, p.b_text)
        n = max(len(p.a_text), 1)
        total += n
        same += ratio * n
    agreement = round(100 * same / total, 2) if total else 100.0

    before = client.stats.as_dict()
    t0 = time.perf_counter()
    domain = args.domain or cfg_get("llm.domain", "机器学习与大模型技术")
    finals, result = run_arbitration(plans, client, domain=domain,
                                     glossary=glossary.confirmed_terms(gl),
                                     batch_size=args.batch_size)
    t_arb = time.perf_counter() - t0
    after = client.stats.as_dict()
    llm_delta = {k: (after[k] - before[k]) if isinstance(after[k], (int, float)) else after[k]
                 for k in ("calls", "retries", "prompt_tokens", "completion_tokens", "seconds")}

    stats = {
        "chunks": len(plans),
        "agreement": agreement,
        "disputes": sum(len(p.disputes) for p in plans),
        "accepted": result.accepted,
        "x": result.x_choices,
        "unresolved": len(result.unresolved),
        "guarded": result.guarded,
        "qwen": {**{k: stops["qwen"][k] for k in ("infer_sec", "rtf", "speedup_x", "peak_vram_gb")},
                 "wall_sec": round(walls["qwen"], 1)},
        "cohere": {**{k: stops["cohere"][k] for k in ("infer_sec", "rtf", "speedup_x", "peak_vram_gb")},
                   "wall_sec": round(walls["cohere"], 1)},
        "llm": llm_delta,
    }

    write_transcript(outdir / "transcript.md", meta["title"], meta, result, stats)
    write_arbitration(outdir / "arbitration.md", meta["title"], result, stats)

    # 术语表自动累积（只写入新出现的词，确认权始终在人手里）
    try:
        qj = next(iter(sorted(workdir.glob(f"qwen_{wav.stem}*.json"))), None)
        cj = next(iter(sorted(workdir.glob(f"cohere_{wav.stem}*.json"))), None)
        if qj and cj:
            glossary.learn(gl, str(qj), str(cj), source=job_id)
            glossary.save(gl)
            (OUTPUT / "glossary.md").write_text(glossary.render_md(gl), encoding="utf-8")
    except Exception as e:  # 术语表是附加功能，失败不影响主流程
        print(f"  术语表更新失败：{type(e).__name__}: {e}")

    summary_stats = {}
    if not args.no_summary:
        from summarize import summarize

        t0 = time.perf_counter()
        print("  生成总结…", flush=True)
        segs = [{"t0": c["t0"], "t1": c["t1"], "text": c["final"]} for c in result.chunks]
        md, summary_stats = summarize(segs, client, meta["title"], meta)
        (outdir / "summary.md").write_text(md, encoding="utf-8")
        print(f"  总结完成（{summary_stats['chars']} 字 → {summary_stats['blocks']} 段，"
              f"{time.perf_counter() - t0:.0f}s）")

    total_sec = time.perf_counter() - t_start
    record = {
        "id": job_id,
        "title": meta["title"],
        "duration_sec": meta.get("duration_sec"),
        "download_sec": round(t_dl, 1),
        "asr_sec": round(t_asr, 1),
        "arbitration_sec": round(t_arb, 1),
        "total_sec": round(total_sec, 1),
        "realtime_x": round((meta.get("duration_sec") or 0) / total_sec, 2) if total_sec else None,
        "stats": stats,
        "summary": summary_stats,
        "llm": client.stats.as_dict(),
        "meta": meta,
        "outputs": sorted(p.name for p in outdir.iterdir()),
    }
    (outdir / "meta.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  → {outdir}（总耗时 {total_sec:.0f}s，{record['realtime_x']}x 实时）")
    return record


def rebuild_index() -> None:
    """扫 output/*/meta.json 重建总索引，跨多次运行也能汇总。"""
    recs = []
    for p in sorted(OUTPUT.glob("*/meta.json")):
        try:
            recs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    recs.sort(key=lambda r: -(r.get("duration_sec") or 0))
    rows = ["| 视频 | 时长 | 分歧 | 采纳 | 未解决 | 一致率 | 总耗时 |", "|---|---|---|---|---|---|---|"]
    lines = ["# 视频转录索引", ""]
    for r in recs:
        s = r["stats"]
        rows.append(
            f"| [{r['title']}]({r['id']}/summary.md) | {mmss(r['duration_sec'] or 0)} | "
            f"{s['disputes']} | {s['accepted']} | {s['unresolved']} | {s['agreement']}% | "
            f"{r['total_sec']}s |"
        )
    lines += rows + ["", f"共 {len(recs)} 个视频。每个目录含 transcript.md / arbitration.md / summary.md / meta.json。"]
    (OUTPUT / "index.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    global OUTPUT, WORK
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*", help="BV 号或链接")
    ap.add_argument("--list", help="从文本文件读目标，一行一个")
    ap.add_argument("--out", default="", help="输出根目录，默认 ./output")
    ap.add_argument("--limit-sec", type=float, default=0.0, help="只处理前 N 秒（调试用）")
    ap.add_argument("--all-pages", action="store_true")
    ap.add_argument("--force", action="store_true", help="忽略音频缓存重新下载")
    ap.add_argument("--keep-audio", choices=["always", "success", "never"], default="always",
                    help="任务结束后是否保留 wav：always 保留 / success 成功才保留 / never 删除")
    ap.add_argument("--max-cache-gb", type=float, default=20.0, help="音频缓存上限，0 不清理")
    ap.add_argument("--no-summary", action="store_true")
    ap.add_argument("--domain", default="", help="给 LLM 的领域提示")
    ap.add_argument("--batch-size", type=int, default=12, help="每次仲裁携带的争议数")
    args = ap.parse_args()

    targets = list(args.targets)
    if args.list:
        targets += [ln.strip() for ln in Path(args.list).read_text(encoding="utf-8").splitlines()
                    if ln.strip() and not ln.startswith("#")]
    if not targets:
        ap.error("至少给一个 BV 号或链接")

    global OUTPUT
    OUTPUT = Path(args.out) if args.out else ROOT / "output"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)

    client = LlmClient()
    gl = glossary.load()
    records, failed = [], []
    for i, t in enumerate(targets, 1):
        print(f"\n=== [{i}/{len(targets)}] {t} ===", flush=True)
        try:
            rec = process(t, args, client, gl)
            records.append(rec)
        except Exception as e:  # 单个视频失败不影响后续
            print(f"  失败：{type(e).__name__}: {e}", file=sys.stderr)
            failed.append({"target": t, "error": f"{type(e).__name__}: {e}"})
        rebuild_index()
    print(f"\n完成 {len(records)} 个，失败 {len(failed)} 个")
    if failed:
        print(json.dumps(failed, ensure_ascii=False, indent=2))
    print(f"索引：{OUTPUT / 'index.md'}")


if __name__ == "__main__":
    main()
