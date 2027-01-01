"""验证 LLM 网关：中文编码、JSON 输出稳定性、长上下文上限、时延。

配置从 config.json 的 llm.providers 或环境变量读取（见 scripts/config.py），
代码里不含任何密钥。

用法：python scripts/llm_probe.py [--long]
"""
from __future__ import annotations

import argparse
import json
import time

import requests

from config import llm_providers


def call(messages: list[dict], max_tokens: int = 800, temperature: float = 0.0) -> dict:
    provider = llm_providers()[0]
    t0 = time.perf_counter()
    r = requests.post(
        provider["base_url"].rstrip("/") + "/chat/completions",
        headers={"Authorization": f"Bearer {provider['api_key']}", "Content-Type": "application/json"},
        json={"model": provider["model"], "messages": messages, "max_tokens": max_tokens,
              "temperature": temperature, "stream": False},
        timeout=300,
    )
    dt = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    msg = data["choices"][0]["message"]
    return {
        "dt": round(dt, 2),
        "backend_model": data.get("model"),
        "usage": data.get("usage"),
        "content": msg.get("content") or "",
        "reasoning_len": len(msg.get("reasoning_content") or ""),
    }


ARB_SYSTEM = (
    "你是中文语音识别结果的仲裁器。用户会给你一段带编号的争议片段，格式为 "
    "「正文中插入 ⟦n:A︱B⟧」表示第 n 处两个识别引擎给出了不同读法。"
    "你要结合大语言模型/深度学习领域知识，判断每一处哪个读法正确；都不对时给出你的答案。"
    "只输出 JSON，不要解释。格式：{\"picks\":[{\"id\":1,\"choice\":\"A\"},{\"id\":2,\"choice\":\"B\"},"
    "{\"id\":3,\"choice\":\"X\",\"text\":\"你给出的正确写法\"}]}"
)

ARB_USER = (
    "上下文：这是一门讲解大语言模型训练原理的课程，讲者在介绍后训练算法。\n"
    "争议片段：\n"
    "后训练的主要算法包括像SFT、OPD、RLHF、⟦1:TRPO︱GRTO⟧，以及RLVR，"
    "还有⟦2:PPO︱PPU⟧这类需要value model的方法。"
    "预训练可以理解成一个规模极大的⟦3:压缩︱雅素︱压缩⟧过程，模型不断预测下一个token。"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--long", action="store_true", help="额外测长上下文")
    args = ap.parse_args()

    print("== 1. 中文编码与基础时延 ==")
    print(json.dumps(call([{"role": "user", "content": "请只回复两个字：收到"}], 50), ensure_ascii=False))

    print("\n== 2. 仲裁 JSON 稳定性（跑 3 次看格式是否稳定） ==")
    for i in range(3):
        out = call([{"role": "system", "content": ARB_SYSTEM},
                    {"role": "user", "content": ARB_USER}], 600)
        txt = out["content"].strip()
        ok, parsed = True, None
        try:
            s = txt[txt.index("{"): txt.rindex("}") + 1]
            parsed = json.loads(s)
        except Exception as e:
            ok = False
            parsed = f"解析失败: {e}"
        print(f"- 第{i+1}次 {out['dt']}s 推理{out['reasoning_len']}字 用量{out['usage']} JSON_OK={ok}")
        print(f"  {json.dumps(parsed, ensure_ascii=False)[:400]}")

    if args.long:
        print("\n== 3. 长上下文（约 3 万字，模拟 30 分钟视频全文） ==")
        filler = "模型在预训练阶段阅读海量文本，学习预测下一个token的分布。" * 700
        try:
            out = call([{"role": "user", "content": filler + "\n\n请用一句话概括上文。"}], 300)
            print(f"成功：{out['dt']}s prompt_tokens={out['usage']['prompt_tokens']} 回复={out['content'][:80]!r}")
        except requests.HTTPError as e:
            print(f"失败：HTTP {e.response.status_code} {e.response.text[:300]}")


if __name__ == "__main__":
    main()
