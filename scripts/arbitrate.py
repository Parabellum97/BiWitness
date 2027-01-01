"""对齐与仲裁：把两份转录压成「带编号争议点的单份文本」，让 LLM 只回选择。

核心思想（为了省 token 且锁死模型能改动的范围）：
  1. 以 A（默认 Qwen）为底稿，只在有分歧的位置插入 ⟦n:A读法︱B读法⟧；
  2. LLM 只返回 picks，代码按原文下标原位替换，永不采纳模型返回的整段文本；
  3. 校验失败 → 回填失败原因重试，最多 3 次 → 仍失败则该处保留 A 并标记「并列」。

标点/空白差异不算分歧（两侧都去掉再比），中文数字 vs 阿拉伯数字算分歧（需要人判断）。
"""
from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from asr_common import strip_map

LATIN = re.compile(r"[a-z0-9]")
MERGE_GAP = 4  # 相邻差异字距 <= 4 个字符时合并为一个争议点，避免碎片化
MAX_SPAN = 24  # 单个争议点的最大跨度（归一化字符）；差异密集区据此切分，防止整段被吞成一个选项


@dataclass
class Dispute:
    id: int
    chunk: int
    a_span: str
    b_span: str
    a_start: int  # 在 A 原文中的起止下标
    a_end: int
    substantive: bool

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "chunk": self.chunk,
            "a": self.a_span,
            "b": self.b_span,
            "substantive": self.substantive,
        }


@dataclass
class ChunkPlan:
    index: int
    t0: float
    t1: float
    a_text: str
    b_text: str
    disputes: list[Dispute] = field(default_factory=list)

    def render(self, mark_spans: bool = True, only: set[int] | None = None) -> str:
        """把 A 原文渲染成带 ⟦n:A︱B⟧ 标记的文本。

        `only` 给定时只有这些编号带标记，其余分歧点按 A 原文平铺：重试补问时用它，
        免得模型看到本次不该回答的编号，反过来被判成非法 id。
        """
        if not self.disputes:
            return self.a_text
        out, cursor = [], 0
        for d in sorted(self.disputes, key=lambda d: d.a_start):
            out.append(self.a_text[cursor : d.a_start])
            if mark_spans and (only is None or d.id in only):
                out.append(f"⟦{d.id}:{d.a_span or '∅'}︱{d.b_span or '∅'}⟧")
            else:
                out.append(d.a_span)
            cursor = d.a_end
        out.append(self.a_text[cursor:])
        return "".join(out)


def build_chunks(a_segments: list[dict], b_segments: list[dict]) -> list[ChunkPlan]:
    if len(a_segments) != len(b_segments):
        raise ValueError(f"块数不一致：{len(a_segments)} vs {len(b_segments)}")
    plans: list[ChunkPlan] = []
    next_id = 1
    for i, (sa, sb) in enumerate(zip(a_segments, b_segments)):
        plan = ChunkPlan(i, sa["t0"], sa["t1"], sa["text"], sb["text"])
        na, ia = strip_map(sa["text"])
        nb, ib = strip_map(sb["text"])
        sm = difflib.SequenceMatcher(a=na, b=nb, autojunk=False)
        raw = []
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            if not na[i1:i2] and not nb[j1:j2]:
                continue
            raw.append([i1, i2, j1, j2])
        merged = _merge_adjacent(_expand_alnum(raw, na, nb), na)
        for i1, i2, j1, j2 in merged:
            if i1 == i2:  # 纯插入：A 侧没有字符，插入点取 i1 处的原文下标
                a_start = a_end = ia[i1] if i1 < len(ia) else len(sa["text"])
            else:
                a_start = ia[i1]
                a_end = ia[i2 - 1] + 1
            a_span = sa["text"][a_start:a_end]
            if j2 > j1:
                b_start = ib[j1]
                b_end = ib[j2 - 1] + 1
                b_span = sb["text"][b_start:b_end]
            else:
                b_span = ""
            left, right = na[i1:i2], nb[j1:j2]
            substantive = bool(LATIN.search(left + right)) or max(len(a_span), len(b_span)) >= 3
            plan.disputes.append(
                Dispute(next_id, i, a_span, b_span, a_start, a_end, substantive)
            )
            next_id += 1
        plans.append(plan)
    return plans


def _is_word_char(ch: str) -> bool:
    """只把拉丁字母和数字视为词内字符。注意 str.isalnum() 对汉字也返回 True，
    若不限制 ASCII，扩展会把整段中文吞成一个争议点。"""
    return ch.isascii() and ch.isalnum()


def _expand_alnum(raw: list[list[int]], na: str, nb: str) -> list[list[int]]:
    """把差异扩展到整段拉丁/数字词边界，让「PPU vs PPO」成为一个整体争议，
    而不是一个孤零零的字母 U/O。中文按字自然切分，不受影响。"""
    out = []
    for i1, i2, j1, j2 in raw:
        while i1 > 0 and _is_word_char(na[i1 - 1]):
            i1 -= 1
        while i2 < len(na) and _is_word_char(na[i2]):
            i2 += 1
        while j1 > 0 and _is_word_char(nb[j1 - 1]):
            j1 -= 1
        while j2 < len(nb) and _is_word_char(nb[j2]):
            j2 += 1
        out.append([i1, i2, j1, j2])
    return out


def _merge_adjacent(raw: list[list[int]], na: str) -> list[list[int]]:
    """把相距很近或重叠的差异合并，避免一个字一个争议点，同时保证区间单调不重叠。"""
    if not raw:
        return []
    merged = [raw[0][:]]
    for cur in raw[1:]:
        prev = merged[-1]
        joined_span = max(cur[1], prev[1]) - min(cur[0], prev[0])
        if cur[0] - prev[1] <= MERGE_GAP and cur[2] - prev[3] <= MERGE_GAP and joined_span <= MAX_SPAN:
            prev[1] = max(prev[1], cur[1])
            prev[3] = max(prev[3], cur[3])
        else:
            merged.append(cur[:])
    # 兜底：A 侧若仍有重叠（扩展造成），合并成一个
    fixed: list[list[int]] = []
    for r in merged:
        if fixed and r[0] < fixed[-1][1]:
            fixed[-1][1] = max(fixed[-1][1], r[1])
            fixed[-1][3] = max(fixed[-1][3], r[3])
        else:
            fixed.append(r)
    return fixed


# ---------------------------------------------------------------- 校验与拼装

def validate_picks(picks: list[dict], disputes: list[Dispute]) -> tuple[dict[int, dict], list[str], list[int]]:
    """返回（可用选择, 致命问题, 缺失的 id）。

    缺失不算致命错误——模型经常只回一部分，缺的那几个单独补问即可；
    只有「id 不存在 / choice 非法 / X 没给 text / 重复」才是致命的。
    """
    valid_ids = {d.id for d in disputes}
    ok: dict[int, dict] = {}
    problems: list[str] = []
    for p in picks:
        try:
            pid = int(p["id"])
        except Exception:
            problems.append(f"id 无法解析：{p!r}")
            continue
        if pid not in valid_ids:
            problems.append(f"id {pid} 不在本次争议列表内")
            continue
        choice = str(p.get("choice", "")).upper()
        if choice not in {"A", "B", "X"}:
            problems.append(f"id {pid} 的 choice={choice!r} 非法")
            continue
        if choice == "X" and not str(p.get("text") or "").strip():
            problems.append(f"id {pid} 选 X 但没给 text")
            continue
        if pid in ok:
            problems.append(f"id {pid} 重复出现")
            continue
        ok[pid] = {"choice": choice, "text": str(p.get("text") or "").strip()}
    missing = sorted(valid_ids - set(ok))
    return ok, problems, missing


DUP_WINDOW = 8  # 只查接缝两侧各 8 个字符，避免把「远处出现同一个词」误判为重复
DUP_GRAM = 4  # 视为重复的最短片段
DUP_EDGE = 3  # 与左右邻接处的最小重叠长度


def _cross_grams(left: str, mid: str, right: str) -> int:
    """mid 与左右相邻文本在接缝处共享的 4-gram 数。

    只看接缝附近，是因为两处独立的重复很常见（例如两个争议点都替换成
    「agent」），那不是坏拼接；真正要拦的是「RLVR以及RLVR」这种接缝处
    原地复读。
    """
    def grams(s: str) -> set[str]:
        return {s[i : i + DUP_GRAM] for i in range(len(s) - DUP_GRAM + 1)}

    g = grams(mid)
    return len(g & grams(left[-DUP_WINDOW:])) + len(g & grams(right[:DUP_WINDOW]))


def _edge_dup(left: str, mid: str, right: str, max_k: int = 12) -> int:
    """mid 与左右邻接处的最大字符重叠长度（不足 DUP_EDGE 记 0）。"""
    best = 0
    for k in range(min(len(left), len(mid), max_k), DUP_EDGE - 1, -1):
        if left[-k:] == mid[:k]:
            best = max(best, k)
            break
    for k in range(min(len(mid), len(right), max_k), DUP_EDGE - 1, -1):
        if mid[-k:] == right[:k]:
            best = max(best, k)
            break
    return best


def _adds_duplication(left: str, mid: str, right: str, baseline: str) -> bool:
    """判断把 mid 换进去是否比原读法新增了重复。

    这类坏拼接的典型样子是「RLVR以及先进的RL」替换成「RLVR以及RLVR」——
    局部看每个字都对，整体读起来重复了一段。判据两条：与左右邻接的新增
    重叠、与左右邻接的新增 4-gram 重合。必须比 A 自身读法更啰嗦才算，
    避免误伤本来就重复的口播。
    """
    if _edge_dup(left, mid, right) > _edge_dup(left, baseline, right):
        return True
    return _cross_grams(left, mid, right) > _cross_grams(left, baseline, right)


def apply_picks(plan: ChunkPlan, picks: dict[int, dict]) -> tuple[str, list[Dispute], list[Dispute]]:
    """按选择原位替换，返回（定稿文本, 未解决争议, 被重复护栏拦下的争议）。

    护栏只会把选择退回 A（默认读法），不会凭空改写，因此最坏情况等于没仲裁。
    """
    out, cursor, unresolved, guarded = [], 0, [], []
    for d in sorted(plan.disputes, key=lambda d: d.a_start):
        out.append(plan.a_text[cursor : d.a_start])
        pick = picks.get(d.id)
        if not pick:
            unresolved.append(d)
            mid = d.a_span
        elif pick["choice"] == "A":
            mid = d.a_span
        else:
            mid = d.b_span if pick["choice"] == "B" else pick["text"]
        if mid != d.a_span:
            left = "".join(out)[-DUP_WINDOW:]
            right = plan.a_text[d.a_end : d.a_end + DUP_WINDOW]
            if _adds_duplication(left, mid, right, d.a_span):
                guarded.append(d)
                mid = d.a_span
        out.append(mid)
        cursor = d.a_end
    out.append(plan.a_text[cursor:])
    return "".join(out), unresolved, guarded


def merge_check(before: str, after: str, max_ratio: float = 0.35) -> list[str]:
    """粗校验：拼装前后长度不应剧烈变化，且不能残留标记。"""
    problems = []
    if "⟦" in after or "⟧" in after:
        problems.append("拼装结果仍含 ⟦⟧ 标记")
    if before:
        delta = abs(len(after) - len(before)) / len(before)
        if delta > max_ratio:
            problems.append(f"长度变化 {delta:.0%}，超过 {max_ratio:.0%} 阈值")
    return problems
