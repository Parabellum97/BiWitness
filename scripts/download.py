"""把 B 站视频的音频拉下来，统一成 16k 单声道 wav 缓存。

用法：
  python scripts/download.py BV1CTbf6CEGu BV1f71RzEEKw
  python scripts/download.py BV1CTbf6CEGu --all-pages --max-cache-gb 20

缓存布局：
  cache/raw/<bvid>_p<N>.<ext>       yt-dlp 原始音频（转 wav 后即删）
  cache/audio/<bvid>_p<N>.wav       16k 单声道，命中即复用
  cache/audio/<bvid>_p<N>.json      meta（标题/时长/UP/发布日/cid）

限速策略：单并发 + 每次间隔 1~3 秒随机 + 失败指数退避，避免触发风控。
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from config import ROOT, ffmpeg

FFMPEG = ffmpeg()
AUDIO_DIR = ROOT / "cache" / "audio"
RAW_DIR = ROOT / "cache" / "raw"

BV_RE = re.compile(r"(BV[0-9A-Za-z]{10})")


def to_url(s: str) -> str:
    """接受完整链接或裸 BV 号（可带 ?p=N）。"""
    s = s.strip()
    if s.startswith("http"):
        return s
    m = BV_RE.search(s)
    if not m:
        raise ValueError(f"无法识别视频标识：{s}")
    return f"https://www.bilibili.com/video/{m.group(1)}"


def page_no(url: str) -> int:
    m = re.search(r"[?&]p=(\d+)", url)
    return int(m.group(1)) if m else 1


def to_wav(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(FFMPEG), "-y", "-loglevel", "error",
        "-i", str(src),
        "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(dst),
    ]
    subprocess.run(cmd, check=True)


def _entry_id(info: dict, fallback: str) -> str:
    """统一成 <BV>_p<N> 形式，便于和 URL 对应。"""
    raw = str(info.get("id") or fallback)
    m = BV_RE.search(raw)
    bv = m.group(1) if m else fallback
    p = info.get("playlist_index") or 1
    return f"{bv}_p{p}"


def fetch_one(url: str, all_pages: bool = False, force: bool = False) -> list[dict]:
    """下载一个视频（或多 P 视频的全部/首页），返回每页的缓存信息。"""
    import yt_dlp

    p = page_no(url)
    probe = AUDIO_DIR / f"{BV_RE.search(url).group(1)}_p{p}.json" if BV_RE.search(url) else None
    if not all_pages and probe and probe.exists() and not force:
        meta = json.loads(probe.read_text(encoding="utf-8"))
        if (AUDIO_DIR / meta["wav"]).exists():
            print(f"  缓存命中：{meta['wav']}")
            return [meta]

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(RAW_DIR / "%(id)s_p%(playlist_index)s.%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
        "socket_timeout": 30,
        "noplaylist": not all_pages,
        "playlist_items": None if all_pages else str(p),
        "ignoreerrors": False,
    }
    infos: list[dict] = []
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
        if info is None:
            raise RuntimeError(f"解析失败：{url}")
        entries = info.get("entries") or [info]
        for e in entries:
            if not e:
                continue
            eid = _entry_id(e, BV_RE.search(url).group(1))
            src = Path(e.get("requested_downloads", [{}])[0].get("filepath") or "")
            if not src.exists():
                cand = list(RAW_DIR.glob(f"{eid}.*"))
                if not cand:
                    raise RuntimeError(f"找不到已下载文件：{eid}")
                src = cand[0]
            wav = AUDIO_DIR / f"{eid}.wav"
            to_wav(src, wav)
            src.unlink(missing_ok=True)
            meta = {
                "id": eid,
                "bvid": BV_RE.search(str(e.get("webpage_url") or url)).group(1),
                "p": e.get("playlist_index") or 1,
                "title": e.get("title"),
                "uploader": e.get("uploader"),
                "upload_date": e.get("upload_date"),
                "duration_sec": e.get("duration"),
                "webpage_url": e.get("webpage_url") or url,
                "wav": wav.name,
                "wav_bytes": wav.stat().st_size,
                "fetched_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            (AUDIO_DIR / f"{eid}.json").write_text(
                json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            infos.append(meta)
            print(f"  下载完成：{eid} 「{meta['title']}」 {meta['duration_sec']}s")
    return infos


def prune_cache(max_gb: float) -> int:
    """按最近使用时间淘汰，直到缓存总量回到上限以内。返回删除的 wav 数。"""
    if max_gb <= 0:
        return 0
    wavs = sorted(AUDIO_DIR.glob("*.wav"), key=lambda x: x.stat().st_mtime)
    total = sum(w.stat().st_size for w in wavs)
    limit = max_gb * 1024**3
    removed = 0
    for w in wavs:
        if total <= limit:
            break
        size = w.stat().st_size
        w.unlink(missing_ok=True)
        w.with_suffix(".json").unlink(missing_ok=True)
        total -= size
        removed += 1
    return removed


def prepare(targets: list[str], all_pages: bool = False, force: bool = False,
            max_cache_gb: float = 20.0, gap: tuple[float, float] = (1.0, 3.0)) -> list[dict]:
    results: list[dict] = []
    for i, t in enumerate(targets):
        url = to_url(t)
        print(f"[{i + 1}/{len(targets)}] {url}")
        for attempt in range(3):
            try:
                results.extend(fetch_one(url, all_pages=all_pages, force=force))
                break
            except Exception as e:  # 网络/风控类失败，退避重试
                wait = 2**attempt * 5
                print(f"  失败（{type(e).__name__}: {e}），{wait}s 后重试", file=sys.stderr)
                time.sleep(wait)
        else:
            print(f"  放弃：{url}", file=sys.stderr)
        if i + 1 < len(targets):
            time.sleep(random.uniform(*gap))
    removed = prune_cache(max_cache_gb)
    if removed:
        print(f"缓存清理：删除 {removed} 个旧音频（上限 {max_cache_gb}GB）")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="+", help="BV 号或视频链接")
    ap.add_argument("--all-pages", action="store_true", help="多 P 视频下载全部分 P")
    ap.add_argument("--force", action="store_true", help="忽略缓存重新下载")
    ap.add_argument("--max-cache-gb", type=float, default=20.0, help="音频缓存上限，0 表示不清理")
    args = ap.parse_args()
    infos = prepare(args.targets, args.all_pages, args.force, args.max_cache_gb)
    print(json.dumps(infos, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
