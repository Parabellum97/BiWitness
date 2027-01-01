"""公共工具：音频读取、按静音切块、文本规范化。

设计目标：两个 ASR 模型拿到完全相同的音频块，逐块对比才有意义。
"""
from __future__ import annotations

import json
import re
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000


def load_wav(path: str | Path) -> np.ndarray:
    """读取 16k 单声道 wav，返回 float32 [-1, 1]。"""
    with wave.open(str(path), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getframerate() != SAMPLE_RATE or wf.getsampwidth() != 2:
            raise ValueError(
                f"需要 16k/单声道/16bit wav，实际 {wf.getframerate()}Hz/{wf.getnchannels()}ch/{wf.getsampwidth()*8}bit"
            )
        raw = wf.readframes(wf.getnframes())
    data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    return data


def _frame_energy(x: np.ndarray, frame: int, hop: int) -> np.ndarray:
    if len(x) < frame:
        return np.array([float(np.sqrt(np.mean(x**2) + 1e-12))])
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    return np.sqrt(np.mean(frames**2, axis=1) + 1e-12)


def split_by_silence(
    x: np.ndarray,
    max_len: float = 28.0,
    min_len: float = 1.0,
    search: float = 2.0,
) -> list[tuple[float, float]]:
    """把长音频切成 <= max_len 的块，切点吸附到附近能量最低处，避免切断词。

    返回 [(start_sec, end_sec), ...]
    """
    total = len(x) / SAMPLE_RATE
    frame, hop = int(0.025 * SAMPLE_RATE), int(0.010 * SAMPLE_RATE)
    energy = _frame_energy(x, frame, hop)
    hop_sec = hop / SAMPLE_RATE

    chunks: list[tuple[float, float]] = []
    start = 0.0
    while total - start > max_len:
        target = start + max_len
        lo = max(start + min_len, target - search)
        hi = min(total - min_len, target + search)
        i0, i1 = int(lo / hop_sec), int(hi / hop_sec)
        if i1 > i0:
            k = i0 + int(np.argmin(energy[i0:i1]))
            cut = k * hop_sec
        else:
            cut = target
        chunks.append((start, cut))
        start = cut
    if total - start > 0.05:
        chunks.append((start, total))
    return chunks


def slice_audio(x: np.ndarray, start: float, end: float) -> np.ndarray:
    return x[int(start * SAMPLE_RATE) : int(end * SAMPLE_RATE)]


_PUNCT = re.compile(r"[\s，。、？！；：“”‘’（）《》【】…—·,\.\?!;:\"'()\[\]<>~`]+")

_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
           "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_UNITS = {"十": 10, "百": 100, "千": 1000}
_NUM_RUN = re.compile(r"[零〇一二三四五六七八九十百千万亿两]+")
# 单个数字后面跟这些量词/单位时也算数字（例如「四月」vs「4月」）
_UNIT_FOLLOW = set("年月日号岁元米吨个次点层倍分秒人位条架艘")


def _cn_to_int(s: str) -> int | None:
    """解析中文数字串，失败返回 None。"""
    if not s:
        return None
    total = section = 0
    number = 0
    for ch in s:
        if ch in _DIGITS:
            number = _DIGITS[ch]
        elif ch in _UNITS:
            section += (number or 1) * _UNITS[ch]
            number = 0
        elif ch == "万":
            total += (section + number) * 10000
            section = number = 0
        elif ch == "亿":
            total = (total + section + number) * 100000000
            section = number = 0
        else:
            return None
    return total + section + number


def normalize(text: str) -> str:
    """对比用规范化：中文数字转阿拉伯数字、去标点空白、统一大小写。

    只影响比较口径，不改动原始转录。两位数以上的中文数字一律转换，
    单个数字只在后面跟量词/单位（含「点」「个」这类）时转换，"一起" 这种词不动。
    """
    def repl(m: re.Match) -> str:
        run = m.group(0)
        nxt = text[m.end() : m.end() + 1]
        if len(run) < 2 and nxt not in _UNIT_FOLLOW:
            return run
        val = _cn_to_int(run)
        return run if val is None else str(val)

    text = _NUM_RUN.sub(repl, text)
    return _PUNCT.sub("", text).lower()


def save_json(path: str | Path, obj) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


_NOISE = re.compile(r"[\s，。、？！；：“”‘’（）《》【】…—·,\.\?;:\"'()\[\]<>~`]+")


def strip_map(text: str) -> tuple[str, list[int]]:
    """去标点/空白并小写，同时返回每个保留下来的字符在原串中的下标。

    与 normalize() 不同，这里不做中文数字转换，保证 1:1 字符映射，
    供仲裁阶段把「差异位置」精确还原成原文切片。
    """
    chars: list[str] = []
    idx: list[int] = []
    for i, ch in enumerate(text):
        if _NOISE.fullmatch(ch):
            continue
        chars.append(ch.lower())
        idx.append(i)
    return "".join(chars), idx
