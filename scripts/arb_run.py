"""把争议点批量送 LLM 仲裁，返回定稿文本与仲裁记录。

契约：模型只回 picks（A / B / X），代码按原文下标原位替换。
校验不过 → 回填问题重试，最多 3 次；仍不过 → 保留 A 并把两读法并列标注。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from llm_client import LlmClient, LlmError
from arbitrate import ChunkPlan, Dispute, apply_picks, validate_picks, merge_check

PICK_SCHEMA = {
    "type": "object",
    "properties": {
        "picks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "integer"},
                    "choice": {"type": "string", "enum": ["A", "B", "X"]},
                    "text": {"type": "string"},
                },
                "required": ["id", "choice"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["picks"],
    "additionalProperties": False,
}

SYSTEM = """你是中文语音识别结果的仲裁器。用户给出一段口播转写，其中形如 ⟦n:A读法︱B读法⟧ 的片段表示两个识别引擎在这里读法不同。

规则：
1. 只判断带编号的位置，绝不改写其他任何文字。
2. 逐条独立判断，结合上下文语义和领域常识；两个引擎都会出错，不要假设某一侧天然更对。
3. 专有名词、英文缩写、数字按该领域公认写法判断（机器学习场景如 PPO、GRPO、TRPO、DPO、SFT、RLHF、Reward Model、Value Model、Transformer、Token）。
4. 只有两读法在语义上确实等价、都不影响理解时（例如「的/地」「就是/技术」这类虚词差异）才选 A。
5. 两读法都错时用 "X"，并在 text 里给出该处唯一正确的替换文本（尽量短）。
6. 必须为每个编号返回一条，只输出 JSON，不要解释，不要 markdown 代码块。

输出格式：{"picks":[{"id":1,"choice":"B"},{"id":2,"choice":"X","text":"GRPO"}]}"""


@dataclass
class ArbResult:
    chunks: list[dict] = field(default_factory=list)
    unresolved: list[dict] = field(default_factory=list)
    decisions: list[dict] = field(default_factory=list)
    accepted: int = 0
    x_choices: int = 0
    guarded: int = 0
    retries: int = 0
    chunks_touched: int = 0


def _render_batch(plans: dict[int, ChunkPlan], batch: list[Dispute]) -> tuple[str, list[Dispute]]:
    """把若干争议点拼成一段请求正文，按块分组，只标记本批要回答的编号。"""
    by_chunk: dict[int, list[Dispute]] = {}
    for d in batch:
        by_chunk.setdefault(d.chunk, []).append(d)
    parts, used = [], []
    for idx, ds in by_chunk.items():
        text = plans[idx].render(only={d.id for d in ds})
        parts.append(f"[片段{idx}] {text}")
        used.extend(ds)
    return "\n\n".join(parts), used


def run_arbitration(
    plans: list[ChunkPlan],
    client: LlmClient,
    domain: str = "",
    glossary: list[str] | None = None,
    batch_size: int = 40,
    max_attempts: int = 3,
) -> tuple[list[str], ArbResult]:
    """返回（逐块定稿文本, 仲裁记录）。"""
    plans_by_index = {p.index: p for p in plans}
    picks: dict[int, dict] = {}
    result = ArbResult()
    glossary = glossary or []

    batches: list[list[Dispute]] = []
    cur: list[Dispute] = []
    for plan in plans:
        if not plan.disputes:
            continue
        chunks_in_cur = {d.chunk for d in cur}
        if cur and (len(cur) + len(plan.disputes) > batch_size or len(chunks_in_cur) >= 3):
            batches.append(cur)
            cur = []
        cur.extend(plan.disputes)
        if len(cur) >= batch_size:
            batches.append(cur)
            cur = []
    if cur:
        batches.append(cur)

    for batch in batches:
        ctx = []
        if domain:
            ctx.append(f"领域：{domain}")
        if glossary:
            ctx.append("术语表（这些是已知正确写法）：" + "、".join(glossary[:80]))

        problems: list[str] = []
        got: dict[int, dict] = {}
        todo = list(batch)
        for attempt in range(max_attempts):
            cur_body, used = _render_batch(plans_by_index, todo)
            ask = "\n".join([p for p in ctx] + ["", "待仲裁片段：", cur_body])
            if problems:
                ask += "\n\n上次输出有问题：" + "；".join(problems[:6]) + "\n请修正后只返回合法 JSON，且每个编号都要给一条。"
            msgs = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": ask},
            ]
            try:
                data = client.chat_json(msgs, PICK_SCHEMA, max_tokens=2000, thinking=False)
            except LlmError as e:
                problems = [f"请求失败：{e}"]
                result.retries += 1
                continue
            ok, problems, missing = validate_picks(data.get("picks", []), used)
            got.update(ok)
            if not missing and not problems:
                break
            result.retries += 1 if problems else 0
            todo = [d for d in used if d.id in set(missing)]
            if not todo:
                break
        picks.update(got)

    finals, unresolved_all = [], []
    guarded_by_chunk: dict[int, list[Dispute]] = {}
    decisions: list[dict] = []
    for p in plans:
        text, unresolved, guarded = apply_picks(p, picks)
        probs = merge_check(p.a_text, text)
        if probs:  # 极端兜底：回到原文
            text, unresolved = p.a_text, list(p.disputes)
        finals.append(text)
        if p.disputes:
            result.chunks_touched += 1
        result.guarded += len(guarded)
        if guarded:
            guarded_by_chunk[p.index] = guarded
        guard_ids = {d.id for d in guarded}
        unresolved_ids = {d.id for d in unresolved}
        for d in unresolved:
            unresolved_all.append(
                {"chunk": p.index, "t0": p.t0, "t1": p.t1, "a": d.a_span, "b": d.b_span, "problems": probs}
            )
        for d in p.disputes:
            pick = picks.get(d.id)
            choice = pick["choice"] if pick else "-"
            if probs:
                used = "A(回退)"
            elif not pick or d.id in unresolved_ids:
                used = "未解决"
            elif choice == "A":
                used = "A"
            elif d.id in guard_ids:
                used = "A(护栏)"
            else:
                used = choice
            if used in {"B", "X"}:
                result.accepted += 1
                if used == "X":
                    result.x_choices += 1
            decisions.append(
                {
                    "id": d.id,
                    "chunk": p.index,
                    "t0": d_t0(p, d),
                    "a": d.a_span,
                    "b": d.b_span,
                    "choice": choice,
                    "used": used,
                    "x_text": pick["text"] if pick and choice == "X" else "",
                    "substantive": d.substantive,
                }
            )

    result.unresolved = unresolved_all
    result.decisions = decisions
    result.chunks = [
        {"index": p.index, "t0": p.t0, "t1": p.t1,
         "disputes": [d.to_dict() for d in p.disputes],
         "guarded": [d.id for d in guarded_by_chunk.get(p.index, [])],
         "final": text}
        for p, text in zip(plans, finals)
    ]
    return finals, result


def d_t0(plan: ChunkPlan, d: Dispute) -> float:
    """争议点所在的近似时间（按字符位置在块内线性插值）。"""
    if not plan.a_text:
        return plan.t0
    ratio = min(max(d.a_start / len(plan.a_text), 0.0), 1.0)
    return round(plan.t0 + ratio * (plan.t1 - plan.t0), 1)


def load_plans(qwen_json: str, cohere_json: str) -> list[ChunkPlan]:
    from pathlib import Path
    from arbitrate import build_chunks

    a = json.loads(Path(qwen_json).read_text(encoding="utf-8"))
    b = json.loads(Path(cohere_json).read_text(encoding="utf-8"))
    return build_chunks(a["segments"], b["segments"])
