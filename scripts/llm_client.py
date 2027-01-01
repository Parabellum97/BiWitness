"""OpenAI 兼容网关客户端：多 provider 切换、JSON schema 强约束、重试与计费统计。

设计要点：
- provider 列表按顺序故障转移，某个服务 5xx/超时就换下一个；
- `thinking=off` 时下发 {"thinking":{"type":"disabled"}}，仲裁阶段用它换来确定性
  （实测 1.06s/6 tokens vs 3.37s/492 tokens）；
- 每次都累计 token 用量，便于事后核对成本。

密钥不写在代码里：provider 从 config.json 的 llm.providers 或环境变量读取，
见 scripts/config.py。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from config import get as cfg_get, llm_providers


@dataclass
class LlmStats:
    calls: int = 0
    retries: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    by_provider: dict[str, int] = field(default_factory=dict)

    def add(self, usage: dict, provider: str, sec: float) -> None:
        self.calls += 1
        self.seconds += sec
        self.prompt_tokens += usage.get("prompt_tokens", 0) or 0
        self.completion_tokens += usage.get("completion_tokens", 0) or 0
        self.by_provider[provider] = self.by_provider.get(provider, 0) + 1

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "retries": self.retries,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "seconds": round(self.seconds, 1),
            "by_provider": self.by_provider,
        }


class LlmError(RuntimeError):
    pass


class LlmClient:
    def __init__(self, providers: list[dict] | None = None, timeout: float | None = None):
        self.providers = providers or llm_providers()
        self.timeout = timeout or float(cfg_get("llm.timeout_sec", 180))
        self.stats = LlmStats()

    # ---- 底层调用 ----
    def _post(self, provider: dict, payload: dict) -> dict:
        url = provider["base_url"].rstrip("/") + "/chat/completions"
        r = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {provider['api_key']}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=self.timeout,
        )
        if r.status_code >= 400:
            raise LlmError(f"HTTP {r.status_code}: {r.text[:300]}")
        return r.json()

    def chat(
        self,
        messages: list[dict],
        max_tokens: int = 1200,
        temperature: float = 0.0,
        json_schema: dict | None = None,
        thinking: bool = True,
        retries: int = 2,
    ) -> str:
        """返回 assistant 文本；带 provider 故障转移与同 provider 重试。"""
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            for provider in self.providers:
                payload: dict[str, Any] = {
                    "model": provider["model"],
                    "messages": messages,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "stream": False,
                }
                if not thinking:
                    payload["thinking"] = {"type": "disabled"}
                if json_schema:
                    payload["response_format"] = {"type": "json_schema", "json_schema": json_schema}
                t0 = time.perf_counter()
                try:
                    data = self._post(provider, payload)
                except (LlmError, requests.RequestException) as e:
                    last_err = e
                    continue
                sec = time.perf_counter() - t0
                self.stats.add(data.get("usage") or {}, provider["name"], sec)
                if attempt:
                    self.stats.retries += 1
                return (data["choices"][0]["message"].get("content") or "").strip()
            time.sleep(1.5 * (attempt + 1))
        raise LlmError(f"所有 provider 均失败：{last_err}")

    def chat_json(
        self,
        messages: list[dict],
        schema: dict,
        max_tokens: int = 1200,
        thinking: bool = False,
        retries: int = 2,
    ) -> dict:
        """要求 JSON 输出并解析；解析失败视为一次失败重试。"""
        last: Exception | None = None
        for _ in range(retries + 1):
            txt = self.chat(
                messages,
                max_tokens=max_tokens,
                json_schema={"name": "arbitration", "strict": True, "schema": schema},
                thinking=thinking,
                retries=0,
            )
            try:
                return json.loads(txt[txt.index("{") : txt.rindex("}") + 1])
            except Exception as e:  # 模型偶尔仍会包 markdown 代码块
                last = e
        raise LlmError(f"JSON 解析失败：{last}")
