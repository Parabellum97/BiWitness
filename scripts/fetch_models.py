"""把两个 ASR 模型权重下到 models/ 下（目录名取自 config.json 的 models.*）。

两个模型都是 Apache-2.0，权重不入库，需要自己下载：

  Qwen3-ASR-1.7B            Qwen/Qwen3-ASR-1.7B
  Cohere Transcribe 2       CohereLabs/cohere-transcribe-2.0

用法：
  python scripts/fetch_models.py                          # 两个都下，自动选后端
  python scripts/fetch_models.py --only qwen              # 只下 Qwen
  python scripts/fetch_models.py --source hf --endpoint https://hf-mirror.com
  python scripts/fetch_models.py --source modelscope      # 国内推荐，但 Cohere 可能没有镜像

后端需要先装一个（主环境即可，不需要 torch）：
  .\\.venv\\Scripts\\python.exe -m pip install -U huggingface_hub
  .\\.venv\\Scripts\\python.exe -m pip install -U modelscope
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from config import cohere_dir, qwen_dir

REPOS = {
    "qwen": ("Qwen/Qwen3-ASR-1.7B", qwen_dir),
    "cohere": ("CohereLabs/cohere-transcribe-2.0", cohere_dir),
}


def _has_weights(d: Path) -> bool:
    """目录里同时有 config.json 与权重文件才算下载完成。"""
    if not d.exists():
        return False
    names = {p.name for p in d.iterdir()}
    weights = any(n.endswith((".safetensors", ".bin", ".gguf")) for n in names)
    return "config.json" in names and weights


def _pick_source(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import modelscope  # noqa: F401
        return "modelscope"
    except ImportError:
        pass
    try:
        import huggingface_hub  # noqa: F401
        return "hf"
    except ImportError:
        raise SystemExit(
            "没找到下载后端：先装一个\n"
            "  pip install -U huggingface_hub\n"
            "  pip install -U modelscope"
        )


def fetch(repo: str, dest: Path, source: str, endpoint: str = "") -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if source == "modelscope":
        from modelscope import snapshot_download

        snapshot_download(repo, local_dir=str(dest))
        return
    if endpoint:
        os.environ["HF_ENDPOINT"] = endpoint
    from huggingface_hub import snapshot_download

    snapshot_download(repo, local_dir=str(dest))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=sorted(REPOS), action="append",
                    help="只下指定模型，可重复；默认两个都下")
    ap.add_argument("--source", choices=["auto", "hf", "modelscope"], default="auto")
    ap.add_argument("--endpoint", default="", help="HF 镜像，例 https://hf-mirror.com")
    ap.add_argument("--force", action="store_true", help="目标目录已完整也重新下")
    args = ap.parse_args()

    source = _pick_source(args.source)
    print(f"下载后端：{source}" + (f"（{args.endpoint}）" if args.endpoint else ""))
    for key in args.only or list(REPOS):
        repo, dest_fn = REPOS[key]
        dest = dest_fn()
        if _has_weights(dest) and not args.force:
            print(f"[跳过] {key}: {dest} 已有权重")
            continue
        print(f"[下载] {repo} → {dest}")
        try:
            fetch(repo, dest, source, args.endpoint)
        except Exception as e:
            hint = ("；该模型可能没有 modelscope 镜像，改用 "
                    "--source hf --endpoint https://hf-mirror.com") if source == "modelscope" else ""
            raise SystemExit(f"{key} 下载失败：{type(e).__name__}: {e}{hint}")
        print(f"[{'完成' if _has_weights(dest) else '注意'}] {dest}")

    print("\n下一步：.\\biw config 自检")


if __name__ == "__main__":
    main()
