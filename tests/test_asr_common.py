"""音频切块与文本规范化的纯函数测试（不需要 GPU、不加载模型）。"""
from __future__ import annotations

import numpy as np
import pytest

from asr_common import normalize, split_by_silence, strip_map


def tone(seconds: float, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.1 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_split_covers_whole_audio_and_respects_max_len():
    audio = tone(75.4)
    spans = split_by_silence(audio, max_len=28.0)
    assert spans[0][0] == 0.0
    assert spans[-1][1] == pytest.approx(len(audio) / 16000, abs=0.01)
    assert all(e > s for s, e in spans)
    # 允许在目标点 ±2 秒内吸附到低能量处
    assert all(e - s <= 28.0 + 2.0 for s, e in spans)
    for (_, prev_end), (next_start, _) in zip(spans, spans[1:]):
        assert prev_end == pytest.approx(next_start, abs=1e-6)


def test_short_audio_stays_in_one_chunk():
    spans = split_by_silence(tone(5.0), max_len=28.0)
    assert len(spans) == 1


def test_strip_map_is_one_to_one_with_original():
    text = "后训练算法包括 SFT、PPO，以及 RLVR。"
    stripped, idx = strip_map(text)
    assert len(stripped) == len(idx)
    for k, original_pos in enumerate(idx):
        assert text[original_pos].lower() == stripped[k]


def test_strip_map_drops_punctuation_and_spaces():
    stripped, _ = strip_map("我们，今天 讲 PPO。")
    assert stripped == "我们今天讲ppo"


def test_normalize_converts_chinese_numbers_but_keeps_idioms():
    assert normalize("二十") == "20"
    assert normalize("四月") == "4月"
    # 单字数字只有后面跟量词/单位才转换；「一起」这类词不动
    assert normalize("一起") == "一起"


def test_normalize_is_stable_for_pure_english():
    assert normalize("PPO 和 PPO") == "ppo和ppo"
