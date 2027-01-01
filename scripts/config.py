"""集中配置：优先环境变量，其次项目根的 config.json，最后内置默认值。

原则：代码里不放任何密钥、不放私人绝对路径。你要换网关、换模型目录、
换 venv 名字，改 config.json 或设环境变量即可，不用动代码。

环境变量（优先级最高，适合 CI/临时覆盖）：
  LLM_BASE_URL   例 https://api.openai.com/v1
  LLM_API_KEY    你的 key
  LLM_MODEL      模型名
  ASR_QWEN_DIR / ASR_COHERE_DIR   模型目录
  ASR_PY_QWEN / ASR_PY_COHERE     两个模型各自的解释器
"""
from __future__ import annotations

import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config.json"

DEFAULTS: dict = {
    "models": {
        "qwen3_asr": "models/qwen3-asr-1.7b",
        "cohere_transcribe": "models/cohere-transcribe-2",
    },
    "pythons": {
        "main": ".venv/Scripts/python.exe",
        "qwen": ".venv-gpu/Scripts/python.exe",
        "cohere": ".venv-cohere/Scripts/python.exe",
    },
    "ffmpeg": "tools/ffmpeg/ffmpeg.exe",
    "llm": {
        "providers": [],
        "domain": "机器学习与大模型技术",
        "timeout_sec": 180,
    },
}


def _load() -> dict:
    cfg = json.loads(json.dumps(DEFAULTS))  # 深拷贝默认值
    if CONFIG_PATH.exists():
        user = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        for section, values in user.items():
            if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
    return cfg


CONFIG = _load()


def get(path: str, default=None):
    """按 "a.b.c" 取值。"""
    node = CONFIG
    for key in path.split("."):
        if not isinstance(node, dict) or key not in node:
            return default
        node = node[key]
    return node


def resolve(p: str | Path) -> Path:
    """把配置里的相对路径解析成绝对路径（相对项目根）。"""
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def llm_providers() -> list[dict]:
    """LLM 供应商列表。环境变量能整体覆盖第一个 provider。"""
    providers = [dict(p) for p in (get("llm.providers") or [])]
    base_url = os.environ.get("LLM_BASE_URL")
    api_key = os.environ.get("LLM_API_KEY")
    model = os.environ.get("LLM_MODEL")
    if base_url or api_key or model:
        first = providers[0] if providers else {"name": "env"}
        providers = [{
            "name": first.get("name", "env"),
            "base_url": base_url or first.get("base_url", ""),
            "api_key": api_key or first.get("api_key", ""),
            "model": model or first.get("model", ""),
        }] + providers[1:]
    providers = [p for p in providers if p.get("base_url") and p.get("api_key") and p.get("model")]
    if not providers:
        raise RuntimeError(
            "没有可用的 LLM 配置：请在 config.json 的 llm.providers 里填 base_url/api_key/model，"
            "或设置环境变量 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL"
        )
    return providers


def qwen_dir() -> Path:
    return resolve(os.environ.get("ASR_QWEN_DIR") or get("models.qwen3_asr"))


def cohere_dir() -> Path:
    return resolve(os.environ.get("ASR_COHERE_DIR") or get("models.cohere_transcribe"))


def python_for(role: str) -> Path:
    """role: main / qwen / cohere"""
    env_key = {"main": "ASR_PY_MAIN", "qwen": "ASR_PY_QWEN", "cohere": "ASR_PY_COHERE"}[role]
    return resolve(os.environ.get(env_key) or get(f"pythons.{role}"))


def ffmpeg() -> Path:
    return resolve(get("ffmpeg"))


def test_config() -> None:
    """自检：能拿到 LLM 配置、模型目录存在、解释器存在。"""
    problems = []
    try:
        provs = llm_providers()
        print(f"[ok] LLM providers: {[p['name'] for p in provs]}")
    except RuntimeError as e:
        problems.append(str(e))
    for label, p in (("qwen 模型", qwen_dir()), ("cohere 模型", cohere_dir())):
        print(f"[{'ok' if p.exists() else '缺失'}] {label}: {p}")
        if not p.exists():
            problems.append(f"{label} 不存在：{p}")
    for role in ("main", "qwen", "cohere"):
        p = python_for(role)
        print(f"[{'ok' if p.exists() else '缺失'}] {role} 解释器: {p}")
        if not p.exists():
            problems.append(f"{role} 解释器不存在：{p}")
    if problems:
        print("\n有问题：")
        for p in problems:
            print(" -", p)
    else:
        print("\n配置自检通过")


if __name__ == "__main__":
    test_config()
