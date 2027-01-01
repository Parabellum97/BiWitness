"""分层总结：把长转写压成结构化 Markdown，全程保留 [mm:ss] 锚点。

分层规则（按字符数，而不是时长，因为中文口播 1 字≈1 token）：
  - ≤ 8k 字：一次调用直接出总结；
  - 8k ~ 30k 字：按约 8~10 分钟一段做 map 提要点，再归并成总结；
  - > 30k 字：map 出来的要点若仍超限，继续递归归并（最多 3 层）。

这样单次请求永远不超过 8k 字符，避免撞上传/上下文上限。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from llm_client import LlmClient

MAX_ONESHOT = 8000  # 单次请求最大字符数
MAX_DEPTH = 3  # 递归归并的最大层数

STRUCT_SYSTEM = """你是中文课程/讲座视频的整理助手。用户会给出一段带 [mm:ss] 时间锚点的口播转写，可能来自语音识别，存在同音错字。
任务：把它整理成结构化的 Markdown 总结，供人快速判断这段视频的内容和是否值得回看。

要求：
1. 忠实原文，不要补充原文没有的知识，不要编造数据。
2. 保留关键时间锚点，格式 [mm:ss]，只标在重要节点上（章节开头、关键结论、例子）。
3. 术语按该领域公认写法（英文缩写用大写，如 PPO、SFT、RLHF、Transformer）。
4. 明显是同音错字的地方按上下文改正；实在无法判断的，在该段末尾用「（此处识别存疑）」标出，不要瞎猜。
5. 不要复述废话、口头语、口头禅。

输出结构（严格按此顺序，标题用二级标题）：
## 一句话概述
## 内容脉络
（分 3~7 个小节，每节一句小标题 + 2~5 个要点，带时间锚点）
## 关键概念
（术语清单，每个一句话解释它在本文里的含义）
## 值得回看的片段
（3~6 条，[mm:ss] + 为什么值得看）
## 识别存疑处
（没有就写「无」）"""

MAP_SYSTEM = """你是转写压缩器。用户给出长视频中的一段带 [mm:ss] 时间锚点的口播转写。
任务：抽取出这一段的所有实质信息，输出要点列表，供后续汇总。

要求：
1. 每条要点一行，以 [mm:ss] 开头（用原文已有的锚点，不要自己编）。
2. 只保留实质内容：定义、结论、步骤、例子、数字、术语。删掉寒暄、重复、语气词。
3. 术语用公认英文写法，明显同音错字按上下文改正。
4. 不要总结成空话，宁可保留原文的具体说法。
5. 输出纯文本列表，不要 Markdown 标题，不要开场白。"""

REDUCE_SYSTEM = """你是汇总器。用户给出同一段视频分块抽取的要点列表（每行带 [mm:ss]）。
任务：合并去重，按时间顺序输出一份紧凑的要点清单。

要求：
1. 保留所有时间锚点，按时间升序排列。
2. 合并重复要点；同一主题的相邻要点可以并成一条。
3. 不要新增信息，不要写成空泛概括。
4. 输出纯文本列表，不要开场白。"""


def paragraphs(segments: list[dict], target_sec: float = 60.0) -> list[dict]:
    """把 ASR 的 28 秒块合并成约一分钟一段，便于阅读和标注锚点。"""
    paras: list[dict] = []
    buf: list[str] = []
    t0 = None
    t1 = None
    for s in segments:
        if t0 is None:
            t0 = s["t0"]
        buf.append(s["text"])
        t1 = s["t1"]
        if t1 - t0 >= target_sec:
            paras.append({"t0": t0, "t1": t1, "text": "".join(buf)})
            buf, t0 = [], None
    if buf:
        paras.append({"t0": t0, "t1": t1, "text": "".join(buf)})
    return paras


def mmss(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 60:02d}:{sec % 60:02d}"


def render(paras: list[dict]) -> str:
    return "\n".join(f"[{mmss(p['t0'])}] {p['text']}" for p in paras)


def build_blocks(paras: list[dict], max_chars: int) -> list[str]:
    """按字符数把段落打包成若干块，每块不超过 max_chars。"""
    blocks: list[str] = []
    cur: list[dict] = []
    size = 0
    for p in paras:
        n = len(p["text"]) + 12
        if cur and size + n > max_chars:
            blocks.append(render(cur))
            cur, size = [], 0
        cur.append(p)
        size += n
    if cur:
        blocks.append(render(cur))
    return blocks


def _chat(client: LlmClient, system: str, user: str, max_tokens: int = 2000) -> str:
    return client.chat(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        max_tokens=max_tokens,
        temperature=0.2,
        thinking=True,
    )


def _reduce_until_fit(notes: list[str], client: LlmClient) -> tuple[str, int]:
    """把要点列表递归归并，直到能塞进一次请求。返回（合并后的要点, 实际归并层数）。"""
    level = 0
    while len("\n".join(notes)) > MAX_ONESHOT and level < MAX_DEPTH:
        groups = build_blocks([{"t0": 0, "t1": 0, "text": n} for n in notes], MAX_ONESHOT // 2)
        notes = [_chat(client, REDUCE_SYSTEM, g, max_tokens=1800) for g in groups]
        level += 1
    return "\n".join(notes), level


def summarize(
    segments: list[dict],
    client: LlmClient,
    title: str = "",
    meta: dict | None = None,
) -> tuple[str, dict]:
    """返回（Markdown 总结, 统计信息）。"""
    paras = paragraphs(segments)
    full = render(paras)
    stats = {"chars": len(full), "paragraphs": len(paras), "blocks": 1, "depth": 0}

    if len(full) <= MAX_ONESHOT:
        body = _chat(
            client,
            STRUCT_SYSTEM,
            f"视频标题：{title}\n\n转写全文：\n{full}",
            max_tokens=3000,
        )
        stats["chars"] = len(full)
    else:
        blocks = build_blocks(paras, MAX_ONESHOT // 2)
        stats["blocks"] = len(blocks)
        notes = []
        for i, b in enumerate(blocks):
            print(f"  总结分段 {i + 1}/{len(blocks)}（{len(b)} 字）…", flush=True)
            notes.append(_chat(client, MAP_SYSTEM, b, max_tokens=1600))
        merged, stats["depth"] = _reduce_until_fit(notes, client)
        body = _chat(
            client,
            STRUCT_SYSTEM,
            f"视频标题：{title}\n\n以下是分块抽取后合并的要点（按时间顺序）：\n{merged}",
            max_tokens=3000,
        )

    head = [f"# {title or '视频'} · 内容总结", ""]
    if meta:
        head.append(
            f"- 时长 {mmss(meta.get('duration_sec') or 0)}｜"
            f"源：{meta.get('webpage_url', '')}｜"
            f"UP：{meta.get('uploader', '')}"
        )
    head.append(f"- 转写 {stats['chars']} 字，分 {stats['blocks']} 段处理（单次请求均 ≤{MAX_ONESHOT} 字）")
    head += ["", ""]
    return "\n".join(head) + body.strip() + "\n", stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("asr_json", help="run_asr.py 产出的 JSON，取其 segments")
    ap.add_argument("--title", default="")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    data = json.loads(Path(args.asr_json).read_text(encoding="utf-8"))
    client = LlmClient()
    md, stats = summarize(data["segments"], client, args.title or Path(args.asr_json).stem, data)
    out = Path(args.out) if args.out else Path(args.asr_json).with_suffix(".summary.md")
    out.write_text(md, encoding="utf-8")
    print(f"{stats} → {out}")


if __name__ == "__main__":
    main()
