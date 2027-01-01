"""术语表：收录「确定正确的专名」与「同一个词的不同拼写」，人工确认后回灌 ASR 与仲裁。

分工要说清楚：
  - 术语表**不做概念统一**。VLM（视觉语言模型）和 vLLM（推理服务）是两个东西，
    它们该不该用哪个，由仲裁器在那个具体争议点判断，不能进全局映射表。
  - 形近词只列成「待判定」并附上下文证据，由人判断是否真是同一个词的错写。

用法：
  python scripts/glossary.py --learn work/<id>/qwen_<id>.json work/<id>/cohere_<id>.json --source <id>
  python scripts/glossary.py --render                  # 重新生成 glossary.md
  python scripts/glossary.py --confirm PPO GRPO SFT    # 标记为已确认（会回灌提示词）
  python scripts/glossary.py --alias CODICE=CORDIS     # 明确“同一词的错写”，合并到主写法
  python scripts/glossary.py --drop 噪音词             # 删除误抽项
  python scripts/glossary.py --auto-confirm-min 3      # 出现≥3 次且无变体时自动确认（默认关闭）

存储：cache/glossary.json（只有「已确认」的词会回灌）
渲染：output/glossary.md（已确认 / 待确认 / 待判定的形近写法 三区）
"""
from __future__ import annotations

import argparse
import difflib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STORE = ROOT / "cache" / "glossary.json"
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9+#._-]{1,}")

# 英文功能词/单位/无信息量的词，不算术语
STOP = {
    "THE", "AND", "FOR", "YOU", "ARE", "BUT", "NOT", "ALL", "CAN", "HAS", "WAS", "OUR", "OUT",
    "OK", "YES", "NO", "OF", "TO", "IN", "IS", "IT", "ON", "AT", "BY", "BE", "AS", "OR", "IF",
    "WE", "US", "SO", "UP", "DO", "GO", "ME", "MY", "HE", "SHE", "THEY", "THIS", "THAT", "WITH",
    "WHY", "HOW", "WHAT", "WHEN", "WHERE", "WHO", "WILL", "WOULD", "SHOULD", "COULD", "MAY",
    "PM", "AM", "PPT", "PDF", "APP", "CPU", "GPU", "NET", "WEB", "TAN", "ADD", "END", "NEW",
    "OLD", "ONE", "TWO", "BIG", "TOP", "GET", "SET", "RUN", "USE", "TRY", "YES", "COD",
}

# 已知的常见技术术语：两个都在这里，就提示“两者都合法，勿合并”
KNOWN_TERMS = {
    "AI", "AGI", "LLM", "VLM", "VLA", "VLLM", "CLIP", "GPT", "GLM", "LLAMA", "QWEN", "DEEPSEEK",
    "ASR", "TTS", "STT", "RAG", "SFT", "RLHF", "PPO", "DPO", "GRPO", "TRPO", "RL", "RLVR",
    "LORA", "MOE", "KV", "API", "SDK", "CLI", "UI", "IDE", "JSON", "TOML", "YAML", "HTML",
    "MCP", "AGENT", "TRANSFORMER", "TOKEN", "EMBEDDING", "ATTENTION", "PROMPT", "CONTEXT",
    "CVPR", "ICCV", "ECCV", "NEURIPS", "ICML", "ICLR", "ACL",
    "STL", "GLB", "PBR", "CFD", "USB", "OS", "VM", "DB", "SQL", "HTTP", "DNS",
}


def load() -> dict:
    if STORE.exists():
        data = json.loads(STORE.read_text(encoding="utf-8"))
    else:
        data = {"terms": {}}
    data.setdefault("terms", {})
    data.setdefault("aliases", {})
    for t in data["terms"].values():
        t.setdefault("count", 0)
        t.setdefault("status", "pending")
        t.setdefault("variants", {})
        t.setdefault("sources", {})
        t.setdefault("sample", {})
    return data


def save(store: dict) -> None:
    STORE.parent.mkdir(parents=True, exist_ok=True)
    STORE.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")


def _snip(text: str, pos: int, pad: int = 26) -> str:
    """取一处上下文，供人判断这个词到底是什么。"""
    s = max(0, pos - pad)
    return text[s : pos + pad].replace("\n", " ").strip()


def _bump(store: dict, key: str, variant: str, source: str = "", t0=None, snippet: str = "") -> None:
    key = store["aliases"].get(key, key)  # 已确认是同一词的错写，计入主写法
    t = store["terms"].setdefault(
        key, {"count": 0, "status": "pending", "variants": {}, "sources": {}, "sample": {}}
    )
    t["count"] += 1
    if variant and variant != key:
        t["variants"][variant] = t["variants"].get(variant, 0) + 1
    if source:
        t["sources"][source] = t["sources"].get(source, 0) + 1
        if not t["sample"] and snippet:
            t["sample"] = {"source": source, "t0": t0, "text": snippet}


def _is_acronym(tok: str) -> bool:
    """自动收录的全大写缩写（PPO、RLHF、SFT）；普通英文单词不进表。"""
    return tok.isupper() and 2 <= len(tok) <= 8 and tok.upper() not in STOP


def _span_tokens(text: str, start: int, end: int) -> list[str]:
    """从原文区间抽完整英文 token；跨区间边界被切断的碎片不算。

    之前的做法是在「去标点后的差异片段」上跑正则，词边界被抹掉，
    于是 else 变成 ELES、routine 变成 TINE、agent 变成 GENT。这里改为
    回到原文取区间，并要求两侧都是非字母数字。
    """
    out = []
    for m in LATIN.finditer(text, start, end):
        s, e = m.start(), m.end()
        if s > 0 and text[s - 1].isascii() and text[s - 1].isalnum():
            continue
        if e < len(text) and text[e].isascii() and text[e].isalnum():
            continue
        out.append(m.group(0))
    return out


def learn(store: dict, qwen_json: str, cohere_json: str, source: str = "") -> None:
    """收录两类候选：两边都认的全大写缩写，以及两份转录分歧处的完整拉丁词。

    不收普通英文单词，也不收被切断的碎片，否则表会被口水词淹没。
    """
    from asr_common import strip_map

    a = json.loads(Path(qwen_json).read_text(encoding="utf-8"))
    b = json.loads(Path(cohere_json).read_text(encoding="utf-8"))

    for data in (a, b):
        for seg in data["segments"]:
            for tok in LATIN.findall(seg["text"]):
                tok = tok.strip("._-")
                if _is_acronym(tok):
                    _bump(store, tok, tok, source, seg["t0"],
                          _snip(seg["text"], max(0, seg["text"].find(tok))))

    for sa, sb in zip(a["segments"], b["segments"]):
        na, ia = strip_map(sa["text"])
        nb, ib = strip_map(sb["text"])
        sm = difflib.SequenceMatcher(a=na, b=nb, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            for text, idx, lo, hi in ((sa["text"], ia, i1, i2), (sb["text"], ib, j1, j2)):
                if lo >= hi:
                    continue
                start, end = idx[lo], idx[hi - 1] + 1
                for tok in _span_tokens(text, start, end):
                    tok = tok.strip("._-")
                    if len(tok) >= 2 and tok.upper() not in STOP:
                        _bump(store, tok.upper(), tok, source, sa["t0"], _snip(text, start))


def suspect_pairs(store: dict, ratio: float = 0.82) -> list[dict]:
    """列出「形近但未必同源」的词对，附证据，供人判断。不做任何自动合并。

    形近本身不是证据：VLM/vLLM、CLIP/CLI、CVPR/ICCV 都是形近而异义。
    所以这里只负责把人和材料凑到一起，判断权留给人（或仲裁器）。
    """
    keys = [k for k, v in store["terms"].items() if v["status"] != "dropped"]
    out = []
    for i, k1 in enumerate(keys):
        for k2 in keys[i + 1 :]:
            r = difflib.SequenceMatcher(a=k1, b=k2).ratio()
            if r < ratio:
                continue
            t1, t2 = store["terms"][k1], store["terms"][k2]
            a, b = (k1, k2) if t1["count"] <= t2["count"] else (k2, k1)
            ta, tb = store["terms"][a], store["terms"][b]
            both_known = a in KNOWN_TERMS and b in KNOWN_TERMS
            same_source = sorted(set(ta["sources"]) & set(tb["sources"]))
            out.append(
                {
                    "a": a, "b": b,
                    "count_a": ta["count"], "count_b": tb["count"],
                    "similarity": round(r, 3),
                    "both_known": both_known,
                    "same_source": same_source,
                    "sample_a": ta["sample"], "sample_b": tb["sample"],
                }
            )
    # 更值得先看的排前面：不是两个常见术语、且同一视频里互相冲突过
    out.sort(key=lambda p: (p["both_known"], -len(p["same_source"]), -p["similarity"]))
    return out


def auto_confirm(store: dict, min_count: int) -> int:
    n = 0
    for v in store["terms"].values():
        if v["status"] == "pending" and v["count"] >= min_count and not v["variants"]:
            v["status"] = "confirmed"
            n += 1
    return n


def alias(store: dict, variant: str, main: str) -> str:
    """把 variant 判定为 main 的错写：合并频次，之后 learn 也直接计入 main。"""
    variant, main = variant.upper(), main.upper()
    if variant == main:
        return f"{variant} 与主写法相同，忽略"
    if main not in store["terms"]:
        return f"主写法 {main} 不在表里，请先 --confirm 它，或检查拼写"
    src = store["terms"].pop(variant, None)
    if src:
        t = store["terms"][main]
        t["variants"][variant] = t["variants"].get(variant, 0) + src["count"]
        for s, n in src["sources"].items():
            t["sources"][s] = t["sources"].get(s, 0) + n
    store["aliases"][variant] = main
    return f"{variant} → {main}（已合并，之后出现的 {variant} 也会计入 {main}）"


def confirmed_terms(store: dict) -> list[str]:
    return sorted(k for k, v in store["terms"].items() if v["status"] == "confirmed")


def asr_context(store: dict, domain: str = "机器学习与大模型技术") -> str:
    """拼成给 Qwen 的提示串；太长反而分心，只取前 60 个。"""
    terms = confirmed_terms(store)[:60]
    if not terms:
        return ""
    return f"这是一段{domain}的中文口播，可能出现的专有名词：" + "、".join(terms) + "。"


def _fmt_sample(s: dict) -> str:
    if not s:
        return "（无上下文）"
    t = s.get("t0")
    stamp = f"{int(t) // 60:02d}:{int(t) % 60:02d} " if isinstance(t, (int, float)) else ""
    return f"{s.get('source', '')} {stamp}「…{s.get('text', '')}…」"


def render_md(store: dict) -> str:
    ok = sorted([(k, v) for k, v in store["terms"].items() if v["status"] == "confirmed"],
                key=lambda x: -x[1]["count"])
    pend = sorted([(k, v) for k, v in store["terms"].items() if v["status"] == "pending"],
                  key=lambda x: -x[1]["count"])
    drop = sorted(k for k, v in store["terms"].items() if v["status"] == "dropped")
    pairs = suspect_pairs(store)

    lines = [
        "# 术语表",
        "",
        "用途只有两个：收录确定正确的专名（会作为提示喂给 Qwen 与仲裁器）；",
        "记录同一个词的不同拼写。**不做概念统一**——形近但含义不同的词不会在这里合并。",
        "",
        "命令：`--confirm <词>` 收录 / `--alias 错写=主写法` 合并同一词的错写 / `--drop <词>` 忽略",
        "",
        f"## 已确认（{len(ok)}）",
        "",
    ]
    for k, v in ok:
        var = "、".join(f"{a}×{n}" for a, n in v["variants"].items())
        lines.append(f"- [x] **{k}**（{v['count']} 次{('；写法：' + var) if var else ''}）")
    if not ok:
        lines.append("（空）")

    lines += ["", f"## 待确认（{len(pend)}）", ""]
    for k, v in pend:
        lines.append(f"- [ ] {k}（{v['count']} 次）")
    if not pend:
        lines.append("（空）")

    lines += [
        "",
        f"## 待判定的形近写法（{len(pairs)} 对，不自动合并）",
        "",
        "形近不代表同源。请按证据判断：确实是同一个词的错读 → `--alias 错写=主写法`；",
        "两个都合法 → 什么都不用做（各自独立参与仲裁判断）。",
        "",
    ]
    for p in pairs:
        if p["both_known"]:
            verdict = "两者都是常见术语，请勿合并"
        elif p["same_source"]:
            verdict = f"在 {'、'.join(p['same_source'])} 里同时出现过，值得核对"
        else:
            verdict = "来自不同视频，多半是两个词"
        lines.append(
            f"- **{p['a']}**（{p['count_a']} 次）↔ **{p['b']}**（{p['count_b']} 次）· "
            f"相似度 {p['similarity']:.2f} · {verdict}"
        )
        lines.append(f"  - {p['a']}：{_fmt_sample(p['sample_a'])}")
        lines.append(f"  - {p['b']}：{_fmt_sample(p['sample_b'])}")
    if not pairs:
        lines.append("（无）")

    if drop:
        lines += ["", f"## 已忽略（{len(drop)}）", ""]
        lines += [f"- {k}" for k in drop]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--learn", nargs=2, metavar=("QWEN_JSON", "COHERE_JSON"))
    ap.add_argument("--source", default="", help="来源标记，写进 sources 与上下文证据")
    ap.add_argument("--confirm", nargs="*", default=[])
    ap.add_argument("--drop", nargs="*", default=[])
    ap.add_argument("--alias", nargs="*", default=[], metavar="VAR=MAIN",
                    help="把形近词判定为同一词的错写，例：--alias VLLM=VLLM")
    ap.add_argument("--auto-confirm-min", type=int, default=0)
    ap.add_argument("--render", action="store_true")
    args = ap.parse_args()

    store = load()
    if args.learn:
        learn(store, args.learn[0], args.learn[1], args.source)
    for k in args.confirm:
        k = store["aliases"].get(k.upper(), k.upper())
        store["terms"].setdefault(k, {"count": 0, "status": "pending", "variants": {},
                                      "sources": {}, "sample": {}})
        store["terms"][k]["status"] = "confirmed"
    for k in args.drop:
        k = store["aliases"].get(k.upper(), k.upper())
        store["terms"].setdefault(k, {"count": 0, "status": "pending", "variants": {},
                                      "sources": {}, "sample": {}})
        store["terms"][k]["status"] = "dropped"
    for spec in args.alias:
        if "=" not in spec:
            print(f"跳过 --alias {spec}：需要 VAR=MAIN 形式")
            continue
        variant, main = spec.split("=", 1)
        print(alias(store, variant, main))
    if args.auto_confirm_min:
        print(f"自动确认 {auto_confirm(store, args.auto_confirm_min)} 项")
    save(store)

    # 任何改动都要重新渲染，否则 --drop / --confirm 后 md 会停在旧状态
    changed = bool(args.learn or args.confirm or args.drop or args.alias
                   or args.auto_confirm_min or args.render)
    if changed:
        md = ROOT / "output" / "glossary.md"
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(render_md(store), encoding="utf-8")
        print(f"术语表 → {md}")
    if args.learn:
        pairs = suspect_pairs(store)
        if pairs:
            print("\n形近词对（不自动合并，需人工判断）：")
            for p in pairs[:20]:
                tag = "两者都合法" if p["both_known"] else f"相似度 {p['similarity']:.2f}"
                print(f"  {p['a']}({p['count_a']}) ↔ {p['b']}({p['count_b']})  {tag}")


if __name__ == "__main__":
    main()
