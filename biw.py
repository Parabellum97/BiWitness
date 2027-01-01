"""BiWitness 短命令入口：省掉 scripts/ 路径。

  biw <BV号或视频链接> [...]     转写并总结（等价 scripts/pipeline.py）
  biw glossary <参数>            术语表（--confirm / --alias / --drop / --render）
  biw fetch-models               下载两个 ASR 模型权重到 models/
  biw config                     配置自检（模型目录、解释器、LLM 是否就位）
  biw --help                     转写命令的完整参数

Windows 上可以直接用同目录的 biw.cmd（.\biw ...），它会自动挑 .venv 里的解释器。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))

USAGE = """BiWitness · 双 ASR 互校 + 分歧仲裁的视频转写

用法:
  biw <BV号或视频链接> [...]    转写并总结，例：biw BV1dLsE6GEwo
  biw glossary <参数>           术语表，例：biw glossary --confirm PPO SFT
  biw fetch-models              下载两个 ASR 模型权重（约 6GB）
  biw config                    配置自检（模型目录 / 解释器 / LLM）
  biw --help                    转写命令的完整参数

第一次使用先跑 biw fetch-models 和 biw config，再 copy config.example.json config.json 填 LLM。"""

GLOSSARY_ALIASES = {"glossary", "terms"}
CONFIG_ALIASES = {"config", "doctor", "check"}
FETCH_ALIASES = {"fetch-models", "fetch_models", "models"}


def main() -> int:
    args = sys.argv[1:]
    if not args or args[0].lower() == "help":
        print(USAGE)
        return 0

    head = args[0].lower()
    if head in GLOSSARY_ALIASES:
        import glossary as mod
        sys.argv = ["glossary"] + args[1:]
    elif head in CONFIG_ALIASES:
        from config import test_config
        test_config()
        return 0
    elif head in FETCH_ALIASES:
        import fetch_models as mod
        sys.argv = ["fetch-models"] + args[1:]
    else:  # 其余全部透传给转写管线，--help / --list 也在其中
        import pipeline as mod
        sys.argv = ["biw"] + args

    mod.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
