"""分层总结的排版逻辑测试：只用桩 client，不发网络请求。"""
from __future__ import annotations

from summarize import _reduce_until_fit, build_blocks, mmss, paragraphs


class BoomClient:
    """被调用就报错——用来证明某条路径不该请求 LLM。"""

    def chat(self, *a, **kw):
        raise AssertionError("不应该调用 LLM")


def segs(n: int, step: float = 28.0) -> list[dict]:
    return [
        {"t0": i * step, "t1": (i + 1) * step, "text": "字" * 20} for i in range(n)
    ]


def test_mmss_formats_over_one_hour():
    assert mmss(0) == "00:00"
    assert mmss(65) == "01:05"
    assert mmss(3661) == "61:01"


def test_paragraphs_merge_chunks_to_about_one_minute():
    paras = paragraphs(segs(6))
    # 每块 28 秒，攒到 >=60 秒才断一段：6 块 → 2 段（84s / 84s）
    assert len(paras) == 2
    assert paras[0]["t0"] == 0.0
    assert paras[0]["t1"] == 84.0
    assert len(paras[0]["text"]) == 60


def test_build_blocks_keeps_each_block_under_limit():
    paras = paragraphs(segs(400))
    blocks = build_blocks(paras, max_chars=4000)
    assert len(blocks) > 1
    assert all(len(b) <= 4000 + 200 for b in blocks)


def test_reduce_is_noop_when_notes_already_fit():
    notes = ["[00:00] 一", "[00:01] 二"]
    merged, depth = _reduce_until_fit(notes, BoomClient())
    assert depth == 0
    assert merged == "\n".join(notes)
