# Agent 操作手册

这份文档写给"拿到用户一个视频链接就要把活干完"的 agent。按顺序执行即可，不需要理解原理（原理见 [architecture.md](architecture.md)）。

所有命令都在**项目根目录**执行，Windows PowerShell 语法。

---

## 0. 先做一次健康检查（每个会话一次）

```powershell
cd <项目根>          # clone 下来的目录，本文档假设叫 biwitness
.\biw config         # 等价于 .\.venv\Scripts\python.exe scripts\config.py
```

如果 `.\biw` 无法执行（PowerShell 执行策略、非 Windows），改用完整形式
`.\.venv\Scripts\python.exe scripts\config.py`，后续命令同理：`.\biw X` ⇔ `.\.venv\Scripts\python.exe scripts\pipeline.py X`。

必须看到 `配置自检通过`。若出现 `缺失`：

- LLM 配置缺失 → 停下来问用户要 `base_url / api_key / model`，填进 `config.json`（模板见 `config.example.json`），**不要写进代码**。
- 模型目录缺失 → `.\biw fetch-models`（约 6GB，国内加 `--source modelscope` 或 `--endpoint https://hf-mirror.com`），仍不行再参照 [setup.md](setup.md)，或请用户确认目录名后改 `config.json` 的 `models`。
- 解释器缺失 → 用户没建 `.venv-gpu` / `.venv-cohere`，参照 [setup.md](setup.md) 建，或在 `config.json` 的 `pythons` 指到已有环境。

---

## 1. 识别输入

用户可能给任意一种形式，都能直接用：

| 用户给的东西 | 原样传给命令即可 |
|---|---|
| `BV1CTbf6CEGu` | 直接用 |
| `https://www.bilibili.com/video/BV1CTbf6CEGu` | 直接用 |
| 带分 P 的链接 `.../video/BV1xxx?p=3` | 直接用（多 P 全要就加 `--all-pages`） |
| 一串链接 | 空格分隔全部传入，或写进 `urls.txt` 用 `--list urls.txt` |
| 手机短链 `b23.tv/xxx` | 需要先解析成 `BV` 号；解析不了就请用户换成完整链接 |

---

## 2. 执行

```powershell
.\biw <链接1> [<链接2> ...]
```

常用变体（按用户诉求选，别自己加戏）：

| 用户说 | 加什么 |
|---|---|
| "只要文稿，不用总结" | `--no-summary` |
| "先看看前几分钟" / 只想验证能不能跑 | `--limit-sec 180` |
| "整季/整个系列都要"（多 P） | `--all-pages` |
| "别占硬盘" | `--keep-audio never --max-cache-gb 5` |
| "重新下，缓存里的不算" | `--force` |
| "输出到别的地方" | `--out <目录>` |
| 非技术/其它领域内容（法务、医学等） | `--domain "医学科普"`，有助于仲裁与总结用词 |

执行期间会打印进度：`下载完成 → [qwen] 推理 → [cohere] 推理 → 生成总结 → → output/<id>`。

**预期节奏**（实测，RTX 3080 Ti Laptop）：总耗时约为视频时长的 1/5，且每个视频有约 2 分钟固定开销（两次解释器启动 + 模型加载）。所以 12 分钟视频约 3 分钟，56 分钟视频约 10 分钟。单个视频跑完前不要并发再起第二个（会抢显存，明确无收益）。

---

## 3. 验收

跑完后按顺序检查，**任一项不过就当失败处理**：

```powershell
# 1) 目录与四件套是否齐全
Get-ChildItem output\<id>

# 2) 关键统计（一致率、分歧数、采纳数、耗时）
Get-Content output\<id>\meta.json -Raw | ConvertFrom-Json | Select-Object id,duration_sec,total_sec,realtime_x

# 3) 文稿首尾抽样，确认不是乱码/空文
Get-Content output\<id>\transcript.md -TotalCount 8
Get-Content output\<id>\transcript.md -Tail 6
```

判定标准：

| 检查项 | 合格线 |
|---|---|
| 文件 | `transcript.md` / `arbitration.md` / `meta.json` 都存在；没加 `--no-summary` 时还要有 `summary.md` |
| 一致率 | `stats.agreement` ≥ 95%（低于 95% 说明音频质量差或两个模型都没听懂，要在汇报里点出来） |
| 未解决分歧 | `stats.unresolved` 占分歧总数 < 5% 属正常 |
| 文稿长度 | 粗略等于"时长秒数 × 3~5 字"，明显偏短说明切块或识别出问题 |
| 总结 | `summary.md` 有「一句话概述 / 内容脉络 / 关键概念 / 值得回看的片段 / 识别存疑处」五个二级标题 |

---

## 4. 汇报格式

给用户的回复固定包含：

1. 一行结论：处理了几个、成功几个。
2. 表格：`标题 | 时长 | 一致率 | 分歧/采纳 | 总耗时`。
3. 链接：`output/index.md`，以及每个视频的 `summary.md`。
4. 需要人处理的事项（如果有）：
   - `summary.md` 的「识别存疑处」里提到的词；
   - `output/glossary.md` 里待确认的术语（数量多时只报数量）；
   - 一致率低于 95% 的视频。

不要输出：中间日志、逐块转录全文、`meta.json` 原始内容。

---

## 5. 失败处理

单个视频失败不会中断整批（脚本会继续跑后面的，最后打印失败清单）。处理顺序：

```powershell
# 1) 看失败视频的子进程日志末尾
Get-Content work\<id>\qwen.log -Tail 30
Get-Content work\<id>\cohere.log -Tail 30
```

2. 对照 [setup.md](setup.md) 末尾的「常见报错对照」定位。
3. 属于网络/风控类（下载失败、超时）→ 原命令重试 1 次即可，`download.py` 自带退避。
4. 仍失败 → 停止重试，把日志最后 20 行贴给用户，说明卡在哪一步（下载 / qwen / cohere / 仲裁 / 总结），**不要连续重试超过 2 次**。

需要单独验证某一环时：

```powershell
# 只跑 Qwen
.\.venv-gpu\Scripts\python.exe scripts\run_asr.py --model qwen --audio cache\audio\<id>.wav --out work\_probe
# 只测 LLM 网关
.\.venv\Scripts\python.exe scripts\llm_probe.py
# 已有两份转录，只重跑仲裁与输出
.\.venv\Scripts\python.exe scripts\compare.py work\<id>\qwen_<id>.json work\<id>\cohere_<id>.json
```

---

## 6. 术语表：什么时候找用户确认

`output/glossary.md` 分三区：

| 区域 | 含义 | 可以做什么 |
|---|---|---|
| 已确认 | 会作为提示词喂给 Qwen 与仲裁器 | 无需操作 |
| 待确认 | 看起来像专名，但还没人确认 | `--confirm <词>` 收录，或 `--drop <词>` 忽略 |
| 待判定的形近写法 | 两个词形近但**未必同源**，附上下文证据 | 只有确认是同一个词的错读时，才 `--alias 错写=主写法` |

**重要：形近不等于同源。** 例如 `VLM`（视觉语言模型）与 `vLLM`（推理服务）、`CLIP`（模型）与 `CLI`（命令行）、`CVPR`/`ICCV`/`ECCV`（三个不同会议）——它们是不同的东西，术语表**不会**也不会被建议合并。看到「两者都是常见术语，请勿合并」的提示时，**不要**执行任何 alias。

```powershell
# 收录确认无误的专名（会回灌）
.\biw glossary --confirm PPO GRPO SFT MCP CVPR

# 只有确认是同一个词的错读时，才合并（之后底层写法也自动计入主写法）
.\biw glossary --alias CODICE=CORDIS

# 清掉噪音（ASR 把中文听成的拉丁碎片，如 UZB、SBX、XM）
.\biw glossary --drop UZB SBX XM CT CD
```

何时打断用户：

- 待确认项 < 15 个、待判定区没有「同一视频里同时出现」的对 → 不必打断，汇报时附文件链接即可。
- 待判定区出现「在两个转录里同时出现过，值得核对」的对，或同一批视频反复出现同一个词的不同写法 → 把那一两对连同上下文贴给用户，请他判断，**不要自己猜着合并**。
- 确认后对**同一批新视频**重跑才会生效（已生成的文稿不会自动回改）。

### 常见噪音：可以直接清掉

ASR 偶尔会把中文听成无意义的拉丁串。这类词的特征很稳定：全大写、2~4 个字符、只出现 1 次、在任何技术语境里都说不通、上下文夹在两个中文词之间。

```powershell
# 已确认的噪音样本，可以照抄
.\biw glossary --drop UZB SBX SVX XM RK RKF BSH V2 CS PY CT CD
```

清掉后会进入「已忽略」区，之后再 `--learn` 也不会重复冒出来。

反例（**不要**当噪音删）：`PI`（Pi Agent）、`H3`（MiniMax H3）、`VLA`、`GLB`、`IK`、`RTF`、`DANCE`（C-Dance）——它们短，但都能在上下文里说通。

---

## 7. 禁止事项

- 不要并行跑多个 `pipeline.py`（显存会冲突，且实测无加速）。
- 不要修改 `scripts/` 下的代码来适配单个视频；需要调参用命令行开关。
- 不要把 `api_key` 写进代码、提交进 git，或打印到对话里。
- 不要删除 `output/` 下已有的产出（重跑会覆盖同名文件，用户可能还要旧版本）。
- 不要为了"更快"跳过仲裁（`--no-summary` 可以跳总结，但没仲裁的输出只剩单模型文稿）。
- 不要用关键词搜索接口找视频（B 站匿名搜索必 412），只处理用户给出的具体链接。

---

## 8. 一句话版

用户给链接 → `.\biw <链接>` → 检查 `output/<id>/` 四件套与 `meta.json` 的一致率 → 回复表格 + `index.md` / `summary.md` 链接 + 待确认术语。
