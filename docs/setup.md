# 环境搭建

本项目实际验证过的组合：Windows 11 + RTX 3080 Ti Laptop 16GB + CUDA 13.0 运行时 + Python 3.12/3.13 共三个环境。

## 为什么需要三个 Python 环境

两个 ASR 模型对 `transformers` 的版本要求互斥，**不能装进同一个环境**：

| 环境 | Python | 关键依赖 | 用途 |
|---|---|---|---|
| `.venv` | 3.12 | requests / numpy / yt-dlp / imageio-ffmpeg / psutil | 编排、下载、仲裁、总结（不碰 torch） |
| `.venv-gpu` | 3.13 | torch 2.13.0+cu130、transformers 4.57.6、qwen-asr 0.0.6 | 跑 Qwen3-ASR-1.7B |
| `.venv-cohere` | 3.13 | 同一份 torch、transformers 5.27.1 | 跑 Cohere Transcribe 2（`CohereAsrV2ForConditionalGeneration` 需要新版本） |

`pipeline.py` 用 `subprocess` 分别调用两个环境，串行执行。环境路径写在 `config.json` 的 `pythons` 里，目录名可以随意改。

> 三个 `.venv*` 都**不入库**（体积大且与本机 CUDA 绑定），clone 下来要按下面三步各建一次。

## 1. 主环境

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -i https://mirrors.aliyun.com/pypi/simple/ `
    -r requirements\main.txt
```

没有 uv 就用 `python -m venv .venv` + `.venv\Scripts\pip install -r requirements\main.txt`。

> 镜像源经验：清华源对部分新 wheel 会返回 403，阿里云源可用。

## 2. 两个 GPU 环境

最省事的方式是从一个**已经装好匹配 CUDA 版 torch** 的环境派生（`--system-site-packages` 继承 torch，只单独装 transformers 与模型库），避免重新下载 3GB 的 torch：

```powershell
# 假设 <EXISTING_PY> 是已有的、torch 可用 GPU 的 Python
& <EXISTING_PY> -m venv --system-site-packages .venv-gpu
& <EXISTING_PY> -m venv --system-site-packages .venv-cohere

# Qwen 环境
uv pip install --python .venv-gpu\Scripts\python.exe -i https://mirrors.aliyun.com/pypi/simple/ `
    "transformers==4.57.6" "qwen-asr==0.0.6"

# Cohere 环境
uv pip install --python .venv-cohere\Scripts\python.exe -i https://mirrors.aliyun.com/pypi/simple/ `
    "transformers==5.27.1"
```

自检：

```powershell
.\.venv-gpu\Scripts\python.exe -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"
.\.venv-cohere\Scripts\python.exe -c "import transformers; print(transformers.__version__)"
```

## 3. 模型权重

两个模型都是 Apache-2.0，权重不入库（几 GB），脚本一键拉：

```powershell
.\biw fetch-models                 # 自动选后端（装了 modelscope 就优先它）
.\biw fetch-models --only qwen     # 只拉其中一个
.\biw fetch-models --source hf --endpoint https://hf-mirror.com
```

对应的仓库与目标目录：

| 模型 | 仓库 | 落到（可在 config.json 改） |
|---|---|---|
| Qwen3-ASR-1.7B | `Qwen/Qwen3-ASR-1.7B` | `models/qwen3-asr-1.7b/` |
| Cohere Transcribe 2 | `CohereLabs/cohere-transcribe-2.0` | `models/cohere-transcribe-2/` |

国内拉取优先 ModelScope（实测 4.7MB/s），HF 直连基本不通、`hf-mirror.com` 约 115KB/s。Cohere 那个模型在 ModelScope 上不一定有镜像，失败就用 `--source hf --endpoint https://hf-mirror.com`。

判定标准很简单：目录里同时有 `config.json`、权重文件（`*.safetensors`）和 `tokenizer*` 就能用；`.\biw config` 也会检查这一点。

> 已知坑：Qwen 目录里如果混进一个损坏的 `tokenizer.json`，加载会直接失败——删掉让模型回落到 `tokenizer_config.json` 即可。

## 4. ffmpeg

`download.py` 通过 `config.json` 的 `ffmpeg` 字段找二进制，不需要系统 PATH：

```powershell
.\.venv\Scripts\python.exe -c "import imageio_ffmpeg, shutil, pathlib; p=imageio_ffmpeg.get_ffmpeg_exe(); d=pathlib.Path('tools/ffmpeg'); d.mkdir(parents=True, exist_ok=True); shutil.copy(p, d/'ffmpeg.exe'); print(d/'ffmpeg.exe')"
```

## 5. 配置 LLM

```powershell
copy config.example.json config.json
```

```jsonc
{
  "llm": {
    "providers": [
      { "name": "my-gateway",
        "base_url": "https://api.openai.com/v1",     // OpenAI 兼容即可
        "api_key": "sk-...",
        "model": "gpt-4o-mini" },
      { "name": "backup", "base_url": "...", "api_key": "...", "model": "..." }  // 可选，故障转移
    ],
    "domain": "机器学习与大模型技术",
    "timeout_sec": 180
  }
}
```

`config.json` 已在 `.gitignore` 里。CI 或临时覆盖可用环境变量：`LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`。

自检（会打印是否拿得到 key、模型目录与解释器是否存在）：

```powershell
.\biw config
```

想先确认网关能力（中文编码、JSON 稳定性、长上下文上限、时延）：

```powershell
.\.venv\Scripts\python.exe scripts\llm_probe.py --long
```

## 6. 运行时环境变量

`pipeline.py` 会自动给子进程设好下面这些，手动跑 `run_asr.py` 时需要自己设：

```powershell
$env:PYTHONPATH = "$PWD\scripts"
$env:USE_HUB_KERNELS = "0"      # Cohere 用纯 PyTorch 内核，避免 hub kernel 下载
$env:HF_HUB_OFFLINE = "1"       # 模型已在本地，禁掉联网
$env:TRANSFORMERS_OFFLINE = "1"
```

> **坑：`PYTHONHOME`**。如果你在 IDE 里启动过 3.12 解释器，环境里可能残留
> `PYTHONHOME=<某个 3.12 目录>`，子进程用 3.13 解释器时会报
> `AssertionError: SRE module mismatch`。`pipeline.py` 已主动清掉该变量；
> 手动跑脚本前建议 `Remove-Item Env:PYTHONHOME`。

## 7. 跑一次冒烟测试

```powershell
# 只处理前 60 秒，不生成总结，输出到临时目录
.\biw BV1z7ss6NEdh --limit-sec 60 --no-summary --out work\_smoke
```

`.\biw` 是仓库根目录的 `biw.cmd`，会自动用 `.venv\Scripts\python.exe`；等价于
`.\.venv\Scripts\python.exe scripts\pipeline.py ...`。非 Windows 用 `python biw.py ...`。

期望看到：缓存命中或下载 → `[qwen] 推理 …` → `[cohere] 推理 …` → 输出目录里出现 `transcript.md` / `arbitration.md` / `meta.json`。

> 注意：每个 ASR 子进程有约 20~30 秒的固定开销（Python 启动 + `import torch`），所以短音频的"推理 6s、进程 34s"是正常现象；长视频摊薄后可忽略。

## 常见报错对照

| 现象 | 原因 | 处理 |
|---|---|---|
| `SRE module mismatch` | 继承了错误的 `PYTHONHOME` | 清掉该环境变量；用 `pipeline.py` 跑 |
| `No module named 'config'` | 没设 `PYTHONPATH=scripts` | 用 `pipeline.py`，或手动设环境变量 |
| `CohereAsrV2ForConditionalGeneration` 不存在 | cohere 环境装成了旧版 transformers | 该环境升到 5.x |
| Qwen 加载失败、提示 tokenizer 解析错误 | 目录里有坏 `tokenizer.json` | 删掉该文件 |
| 下载 403 或被风控 | 请求太密 | 保持单并发；`download.py` 已有 1~3s 间隔与退避 |
| 仲裁阶段报 `所有 provider 均失败` | key/地址/额度 | `scripts/llm_probe.py` 单独验证 |
| 显存不足 | 两个模型同时驻留 | 不要并行；本项目串行执行，单模型峰值约 5GB |
