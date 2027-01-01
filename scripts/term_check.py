"""检查英文技术术语在两个模型转录里的保留情况。

学习类视频常见「中文为主 + 英文专有名词」的混说。这个脚本回答两件事：
  1. 每个预期术语各自出现了多少次（0 = 被漏掉或被音译/汉化）；
  2. 两份转录里拉丁字母词的清单差异（只在一边出现的词往往是错读）。

用法：
  python scripts/term_check.py out/qwen_llm_xxx.json out/cohere_llm_xxx.json
  python scripts/term_check.py a.json b.json --terms terms.txt
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

DEFAULT_TERMS = [
    "Transformer", "Token", "Tokenization", "Embedding", "Attention", "Prompt",
    "SFT", "RLHF", "RL", "PPO", "DPO", "OPD", "LoRA", "MoE", "RAG", "Agent",
    "LangChain", "LangGraph", "DeepAgent", "AgentSkills", "Fine-tune", "Pretrain",
    "Batch", "Epoch", "Gradient", "Inference", "Context", "KV Cache", "GPU", "CPU",
    "API", "JSON", "Python", "PyTorch", "Hugging Face", "OpenAI", "GPT", "BERT",
    "Llama", "Qwen", "DeepSeek", "ChatGPT", "Claude", "Gemini", "Scaling Law",
    "Chain of Thought", "CoT", "Rerank", "Vector", "Top-k", "Temperature",
]

LATIN_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\.\-_]*")


def load_text(path: Path) -> str:
    data = json.loads(path.read_text(encoding="utf-8"))
    return "".join(seg["text"] for seg in data["segments"])


def count_term(text: str, term: str) -> int:
    # 忽略大小写与连字符差异；中文里夹的英文按原词匹配
    pattern = re.escape(term).replace(r"\ ", r"[\s\-]?")
    return len(re.findall(pattern, text, flags=re.IGNORECASE))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("json_a")
    ap.add_argument("json_b")
    ap.add_argument("--terms", help="术语清单文件，一行一个；不给则用内置 LLM 常用术语")
    args = ap.parse_args()

    pa, pb = Path(args.json_a), Path(args.json_b)
    ta, tb = load_text(pa), load_text(pb)
    terms = DEFAULT_TERMS
    if args.terms:
        terms = [l.strip() for l in Path(args.terms).read_text(encoding="utf-8").splitlines() if l.strip()]

    name_a = json.loads(pa.read_text(encoding="utf-8"))["model"]
    name_b = json.loads(pb.read_text(encoding="utf-8"))["model"]

    print(f"| 术语 | {name_a} | {name_b} | 说明 |")
    print("|---|---|---|---|")
    missing = {name_a: [], name_b: []}
    for term in terms:
        ca, cb = count_term(ta, term), count_term(tb, term)
        note = ""
        if ca and not cb:
            note = f"{name_b} 漏掉/音译"
            missing[name_b].append(term)
        elif cb and not ca:
            note = f"{name_a} 漏掉/音译"
            missing[name_a].append(term)
        elif not ca and not cb:
            note = "两者都没出现（视频可能没提）"
        print(f"| {term} | {ca} | {cb} | {note} |")

    tok_a = Counter(t.lower() for t in LATIN_TOKEN.findall(ta))
    tok_b = Counter(t.lower() for t in LATIN_TOKEN.findall(tb))
    only_a = sorted(set(tok_a) - set(tok_b))
    only_b = sorted(set(tok_b) - set(tok_a))
    print(f"\n拉丁词种类：{name_a} {len(tok_a)} 种 / {name_b} {len(tok_b)} 种；"
          f"仅 {name_a} 有 {len(only_a)} 种，仅 {name_b} 有 {len(only_b)} 种")
    print(f"\n仅 {name_a} 出现（前 40）：{', '.join(only_a[:40])}")
    print(f"\n仅 {name_b} 出现（前 40）：{', '.join(only_b[:40])}")

    if missing[name_a] or missing[name_b]:
        print("\n单向缺失：", {k: v for k, v in missing.items() if v})


if __name__ == "__main__":
    main()
