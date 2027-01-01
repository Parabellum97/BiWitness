# BiWitness · 双 ASR 互校 + 分歧仲裁的视频转写

[![ci](https://github.com/Parabellum97/BiWitness/actions/workflows/ci.yml/badge.svg)](https://github.com/Parabellum97/BiWitness/actions/workflows/ci.yml)

> Two independent ASR transcripts, cross-checked block by block. An LLM only arbitrates the places where they disagree — never rewrites the text.
>
> English: [README.en.md](README.en.md)

把 B 站视频的音频转成**一份可信的中文文稿 + 一份结构化总结**。

> 名字来源：`bi` 既是 bilibili，也是「二」——两路互相独立的转录；`witness` 取法律上的**两名证人规则**（two-witness rule）：两份独立证词互相印证，只在冲突处才需要裁决者。
>
> 下载层用 yt-dlp，其他站点理论可用，但本项目只在 B 站上验证过。

**环境门槛**：NVIDIA 显卡（单模型峰值约 5GB 显存）、Python 3.10+、约 15GB 磁盘（两个模型权重）。纯 CPU 未测试，速度会慢一两个数量级。

核心思路不是"上一个更强的 ASR"，而是**用两个独立 ASR 交叉验证，只在有分歧的地方让 LLM 做最小判断**：

```
B 站链接
   │  yt-dlp 单并发下载 + ffmpeg 转 16k 单声道（缓存复用）
   ▼
┌──────────────── 同一份音频，同样的静音切块（≤28s）────────────────┐
│  Qwen3-ASR-1.7B（约 19~22x 实时）      Cohere Transcribe 2（约 25~32x 实时）│
└───────────────────────────────┬──────────────────────────────────┘
                                ▼
                      逐块字符级对齐，抽出分歧点
                                ▼
       把 A 侧原文写成「…前文⟦3:PPO︱PPU⟧后文…」，只让 LLM 回 picks
                                ▼
             代码按原文下标原位替换（永不采纳整段重写）
                   校验不过 → 重试 3 次 → 仍不过则保留 A 并并列标注
                                ▼
        transcript.md（带 [mm:ss]）+ arbitration.md（分歧与采纳记录）
                                ▼
          分层总结（≤8k 字单次；更长则 map → 递归 reduce）→ summary.md
```

## 为什么这样做

单个 ASR 的错误是**随机且局部**的（同音字、英文专名、数字），两个模型独立出错的位置高度不重合——实测 6 个视频字符一致率 96.1%~99.7%，剩下那 0.3%~3.9% 正好是真正需要人看一眼的地方。

全量让 LLM 重写文稿既贵又不可控；只让它对争议点做**三选一（A / B / 自己给答案）**，成本低、可校验、可回滚：

| 56 分钟视频实测 | 数值 |
|---|---|
| 分歧点 | 467 处（实质 179 / 琐碎 288） |
| LLM 调用 | 51 次（批量，每次 ≤12 个争议点、不跨块） |
| token | 31.2k prompt + 4.3k completion |
| 修正 | 采纳 B 210 处、两读法都错自己给答案 19 处（如 `Closer Code`/`cloud code` → `Claude Code`） |
| 端到端 | 635 秒（5.4x 实时），其中 ASR 296s、仲裁 79s、总结 207s |

## 实测性能（RTX 3080 Ti Laptop 16GB，bf16，串行）

| 视频时长 | Qwen3-ASR | Cohere Transcribe 2 | 一致率 | 端到端 |
|---|---|---|---|---|
| 11:47 | 37.6s（18.8x） | 27.1s（26.1x） | 99.73% | 160s |
| 12:50 | 40.2s（19.2x） | 31.3s（24.7x） | 98.04% | 168s |
| 20:45 | 56.6s（22.0x） | 46.4s（26.9x） | 98.80% | 208s |
| 28:07 | 85.0s（19.8x） | 57.7s（29.3x） | 97.43% | 337s |
| 34:35 | 93.1s（22.3x） | 64.4s（32.2x） | 97.83% | 389s |
| 56:41 | 177.4s（19.2x） | 119.2s（28.5x） | 96.08% | 635s |

两个模型各自峰值显存约 5.0GB / 4.8GB，**不能同时驻留**（16GB 卡上并行也没收益，实测并行 99.9s vs 串行 87.4s），所以按进程串行跑。

## 快速开始

它是脚本集合而不是 pip 包，不需要 `pip install -e .`；但 `.venv` 不入库，环境要自己建一次（为什么需要三个解释器见 [docs/setup.md](docs/setup.md)）。

```powershell
# 1) 主环境（编排/下载/仲裁/总结，不碰 torch）
python -m venv .venv
.\.venv\Scripts\pip install -r requirements\main.txt
#    另外两个 GPU 环境要继承一份可用的 CUDA torch，命令见 docs/setup.md 第 2 节

# 2) 下载两个模型权重（约 6GB；国内可换镜像，见下）
.\biw fetch-models

# 3) 配置 LLM（config.json 已被 .gitignore 忽略，不会进版本库）
copy config.example.json config.json   # 填入 base_url / api_key / model
.\biw config                           # 自检：模型目录、解释器、LLM 是否就位

# 4) 一个链接直接跑
.\biw BV1dLsE6GEwo

# 5) 多个链接 / 一个清单文件
.\biw BV1xxx BV1yyy
.\biw --list urls.txt

# 6) 术语表与其它子命令
.\biw glossary --confirm PPO GRPO SFT
.\biw glossary --render
.\biw --help                           # 转写命令的全部参数
```

模型权重来自 Hugging Face，两个都是 Apache-2.0：`Qwen/Qwen3-ASR-1.7B`、`CohereLabs/cohere-transcribe-2.0`。国内拉不动时用 `.\biw fetch-models --source modelscope` 或 `.\biw fetch-models --endpoint https://hf-mirror.com`。

`.\biw` 是同目录 `biw.cmd` 的包装，会自动挑 `.venv\Scripts\python.exe`；非 Windows 或想显式指定解释器时用 `python biw.py ...`，两者等价于 `.\.venv\Scripts\python.exe scripts\pipeline.py ...`。

产出在 `output/`：

```
output/
├─ index.md                     总索引（时长、分歧、采纳、一致率、耗时）
├─ glossary.md                  术语表（已确认 / 待确认）
└─ BV1xxx_p1/
   ├─ transcript.md             定稿文稿，按分钟分段，带 [mm:ss]
   ├─ arbitration.md            每处分歧的 A/B 读法、模型选择、实际采用
   ├─ summary.md                一句话概述、内容脉络、关键概念、值得回看、识别存疑
   └─ meta.json                耗时、速度、显存、token 用量、缓存信息
```

**术语表在哪**：人看 `output/glossary.md`（跑完自动生成），机器读 `cache/glossary.json`。

它只做两件事：收录确定正确的专名（回灌 Qwen 的 `context` 与仲裁提示）、记录**同一个词的不同拼写**。它**不做概念统一**——`VLM`（视觉语言模型）和 `vLLM`（推理服务）虽然形近，但各自独立，不会被合并；这类形近词只列在「待判定的形近写法」区，附上出现位置和上下文，由人判断。

```powershell
# 收录 / 合并同一词的错写 / 忽略噪音
.\biw glossary --confirm PPO GRPO SFT
.\biw glossary --alias CODICE=CORDIS   # 只有确认是同一个词的错读时才合并
.\biw glossary --drop UZB SBX SVX XM RK RKF BSH V2 CS PY CT CD
```

## 常用开关

参数都加在 `.\biw` 后面，例如 `.\biw BV1xxx --no-summary --keep-audio never`。

| 参数 | 作用 |
|---|---|
| `--keep-audio always\|success\|never` | 任务结束后是否保留 wav；默认 `always` |
| `--max-cache-gb 20` | 音频缓存上限，超出按最近使用淘汰 |
| `--no-summary` | 只出文稿与仲裁报告，不调 LLM 做总结 |
| `--limit-sec 120` | 只处理前 N 秒，调试用 |
| `--all-pages` | 多 P 视频下载全部分 P |
| `--out dir` | 换输出目录 |
| `--domain "..."` | 给仲裁与总结的领域提示 |

## 开发

```powershell
.\.venv\Scripts\python.exe -m pytest      # 25 个用例，纯 CPU，不需要模型/GPU/网络
```

CI 跑同一套（`.github/workflows/ci.yml`）。改 `arbitrate.py` / `arb_run.py` 前先看这批用例——它们锁的是 picks 契约和重复护栏。

## 文档

- [docs/setup.md](docs/setup.md)：三个 Python 环境、模型下载、ffmpeg、镜像源、常见报错
- [docs/agent-guide.md](docs/agent-guide.md)：**给 agent 用的操作手册**——"给链接 → 执行 → 验收 → 汇报"的固定流程
- [docs/architecture.md](docs/architecture.md)：切块、对齐、picks 契约、重复护栏、分层总结、成本模型、已知限制
- [docs/example/](docs/example/)：一份真实产出（transcript / arbitration / summary 各一段），先看效果再决定要不要跑
- [README.en.md](README.en.md)：English version

## 目录结构

```
biwitness/
├─ biw.py              短命令入口（biw <链接> / biw glossary / biw fetch-models / biw config）
├─ biw.cmd             Windows 包装，自动使用 .venv 解释器
├─ scripts/
│  ├─ pipeline.py      端到端入口（下载 → 双 ASR → 仲裁 → 总结 → 输出）
│  ├─ download.py      yt-dlp 下载 + ffmpeg 转码 + 缓存与 LRU
│  ├─ run_asr.py       单模型推理（两个 venv 各跑一次）
│  ├─ asr_common.py    音频读取、静音切块、文本规范化
│  ├─ arbitrate.py     对齐、争议点切分、picks 校验、原位拼装、重复护栏
│  ├─ arb_run.py       批量仲裁、重试、决策记录
│  ├─ summarize.py     分层总结（单次 / map-reduce）
│  ├─ glossary.py      术语表累积与确认
│  ├─ llm_client.py    OpenAI 兼容客户端（多 provider、json_schema、计时计费）
│  ├─ config.py        配置读取（config.json + 环境变量）
│  ├─ fetch_models.py  拉两个 ASR 权重（HF / ModelScope）
│  └─ compare.py / term_check.py / llm_probe.py   诊断与对比工具
├─ tests/              pytest（picks 契约、对齐、切块，纯 CPU）
├─ requirements/       主环境与两个模型环境的依赖清单
├─ config.example.json 配置模板
├─ .gitignore          排除密钥、环境、模型、缓存、产出与素材
└─ docs/
```

## 已知限制

- 两个模型**同时错**的同音词无法被发现（如「会话」被两边都听成「绘画」），这类问题只能靠术语表或人工通读；`summary.md` 会把可疑处标为「识别存疑」。
- 只有中文 + 英文专名这条路径经过验证；换语种要直接改 `run_asr.py` 的 `--language` / `--cohere-language`（`pipeline.py` 未透传），且提示词与阈值都未针对英文调过。
- 只在 Windows + 单卡验证过，Linux 与多卡未测。
- `pip`/`venv` 版本、CUDA 版本组合敏感，见 docs/setup.md。

## 许可与免责

本项目代码 MIT，见 [LICENSE](LICENSE)。两个模型权重不入库，各自许可见上游：Qwen3-ASR 与 Cohere Transcribe 2 均为 Apache-2.0。

仅用于个人学习与资料整理；下载的音视频版权归原作者，请勿二次分发。使用第三方 LLM 时，转写文本会发送到你配置的服务商，请自行评估合规性。

欢迎 issue 与 PR。改代码前建议先读 [docs/architecture.md](docs/architecture.md) 的第 4 节（picks 契约）和第 6 节（术语表为何不做自动合并）——这两处是最容易被"优化"坏的地方。
