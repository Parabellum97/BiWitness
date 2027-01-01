"""对齐与仲裁的纯函数测试：picks 契约是最容易被"优化"坏的地方，先锁住行为。

这些都是纯 CPU 逻辑，不需要模型、不需要 GPU、也不发网络请求。
"""
from __future__ import annotations

import pytest

from arbitrate import (
    Dispute,
    ChunkPlan,
    _adds_duplication,
    apply_picks,
    build_chunks,
    merge_check,
    validate_picks,
)


def segs(*texts: str) -> list[dict]:
    """按 10 秒一块造两份转录的 segment 列表。"""
    return [{"t0": i * 10.0, "t1": (i + 1) * 10.0, "text": t} for i, t in enumerate(texts)]


# ---------------------------------------------------------------- 分歧抽取

def test_latin_diff_becomes_one_substantive_dispute():
    plans = build_chunks(segs("这类方法包括PPO"), segs("这类方法包括PPU"))
    assert len(plans) == 1
    (d,) = plans[0].disputes
    # 整段拉丁词是一个争议点，而不是孤零零的字母 U/O
    assert d.a_span == "PPO"
    assert d.b_span == "PPU"
    assert d.substantive is True
    # 下标必须能精确切回原文
    assert plans[0].a_text[d.a_start : d.a_end] == "PPO"


def test_punctuation_only_difference_is_not_a_dispute():
    plans = build_chunks(segs("我们，今天讲 PPO。"), segs("我们今天讲 PPO"))
    assert plans[0].disputes == []


def test_insertion_on_a_side_keeps_index_valid():
    plans = build_chunks(segs("我们讲强化学习"), segs("我们讲强化学习啊"))
    (d,) = plans[0].disputes
    assert d.a_span == ""            # A 侧没有字，纯插入
    assert d.a_start == d.a_end
    assert plans[0].a_text[d.a_start : d.a_end] == ""


def test_chunk_count_mismatch_raises():
    with pytest.raises(ValueError):
        build_chunks(segs("一"), segs("一", "二"))


# ---------------------------------------------------------------- 渲染

def test_render_only_marks_requested_ids():
    plans = build_chunks(segs("SFT、PPO 和 RLVR"), segs("SFT、PPU 和 RLVR"))
    plan = plans[0]
    full = plan.render()
    assert "⟦" in full
    only = plan.render(only=set())      # 什么都不标记时应回落到 A 原文
    assert only == plan.a_text
    assert "⟦" not in only


# ---------------------------------------------------------------- 校验

def test_validate_picks_accepts_all_three_choices():
    ds = [Dispute(1, 0, "A1", "B1", 0, 2, True), Dispute(2, 0, "A2", "B2", 3, 5, True)]
    ok, problems, missing = validate_picks(
        [{"id": 1, "choice": "A"}, {"id": 2, "choice": "X", "text": "PPO"}], ds
    )
    assert problems == [] and missing == []
    assert ok[2] == {"choice": "X", "text": "PPO"}


def test_validate_picks_reports_bad_input_as_fatal():
    ds = [Dispute(1, 0, "A", "B", 0, 1, True)]
    _, problems, _ = validate_picks(
        [
            {"id": 99, "choice": "A"},        # id 不在列表里
            {"id": 1, "choice": "C"},          # choice 非法
        ],
        ds,
    )
    assert any("不在本次争议列表内" in p for p in problems)
    assert any("非法" in p for p in problems)


def test_validate_picks_treats_missing_as_non_fatal():
    ds = [Dispute(1, 0, "A", "B", 0, 1, True), Dispute(2, 0, "C", "D", 6, 7, True)]
    ok, problems, missing = validate_picks([{"id": 1, "choice": "B"}], ds)
    assert problems == []
    assert missing == [2]      # 缺的不算致命，下一轮只补问这个


def test_validate_picks_requires_text_for_x():
    ds = [Dispute(1, 0, "A", "B", 0, 1, True)]
    _, problems, _ = validate_picks([{"id": 1, "choice": "X"}], ds)
    assert any("没给 text" in p for p in problems)


# ---------------------------------------------------------------- 原位拼装

def test_apply_picks_replaces_in_place_and_keeps_other_text():
    plan = build_chunks(segs("用PPO训练"), segs("用PPU训练"))[0]
    d = plan.disputes[0]
    text, unresolved, guarded = apply_picks(plan, {d.id: {"choice": "B", "text": ""}})
    assert text == "用PPU训练"
    assert unresolved == [] and guarded == []


def test_apply_picks_uses_x_text_not_model_rewrite():
    plan = build_chunks(segs("用PPO训练"), segs("用PPU训练"))[0]
    d = plan.disputes[0]
    text, _, _ = apply_picks(plan, {d.id: {"choice": "X", "text": "GRPO"}})
    assert text == "用GRPO训练"


def test_apply_picks_keeps_a_when_no_pick():
    plan = build_chunks(segs("用PPO训练"), segs("用PPU训练"))[0]
    text, unresolved, _ = apply_picks(plan, {})
    assert text == "用PPO训练"
    assert len(unresolved) == 1


def test_duplication_guard_blocks_reading_that_repeats_context():
    # "RLVR以及" + 把后面的 RL 换成 RLVR → 读成 "RLVR以及RLVR"，比 A 自身更啰嗦
    assert _adds_duplication("用RLVR以及", "RLVR", "的方法", baseline="RL") is True
    # 正常替换不该被判成复读
    assert _adds_duplication("用监督学习", "GRPO", "训练", baseline="PPO") is False


def test_apply_picks_guard_falls_back_to_a_and_records_it():
    plan = build_chunks(segs("用RLVR以及RL的方法"), segs("用RLVR以及RLVR的方法"))[0]
    d = plan.disputes[0]
    text, _, guarded = apply_picks(plan, {d.id: {"choice": "B", "text": ""}})
    assert [g.id for g in guarded] == [d.id]
    assert text == plan.a_text          # 护栏只退回 A，不凭空改写


# ---------------------------------------------------------------- 粗校验

def test_merge_check_flags_leftover_marks_and_length_jump():
    assert merge_check("原文", "原文") == []
    assert merge_check("原文", "原⟦1:A︱B⟧文")       # 残留标记
    assert merge_check("一二三四", "一")             # 长度剧烈变化
