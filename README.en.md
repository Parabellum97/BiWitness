# BiWitness · two ASR transcripts cross-checked, an LLM only arbitrates the disagreements

[![ci](https://github.com/Parabellum97/BiWitness/actions/workflows/ci.yml/badge.svg)](https://github.com/Parabellum97/BiWitness/actions/workflows/ci.yml)

[中文版 README](README.md)

Turn a Bilibili talk into **one trustworthy Chinese transcript plus a structured summary**.

Two independent ASR engines transcribe the same audio block by block. Wherever they disagree, a small LLM is asked to pick between the two readings (or supply a third). It is never allowed to rewrite the text — code splices the chosen span back into the original at the exact offset.

> The name: `bi` is both bilibili and "two"; `witness` is the legal two-witness rule — two independent testimonies, and an arbiter only for the places they conflict.
>
> Downloads use yt-dlp, so other sites should work in theory, but the project has only been validated on Bilibili.

**Requirements**: an NVIDIA GPU (peak ~5GB VRAM per model), Python 3.10+, ~15GB disk for both model weights. CPU-only is untested and would be one to two orders of magnitude slower.

The point is not "use a stronger ASR" but **cross-validation between two independent ASRs, with the LLM making the smallest possible judgement only where they diverge**:

```
video URL
   │  yt-dlp, single concurrency + ffmpeg to 16k mono (cached)
   ▼
┌────────── same audio, same silence-aligned chunks (≤28s) ──────────┐
│  Qwen3-ASR-1.7B (~19–22x realtime)     Cohere Transcribe 2 (~25–32x) │
└──────────────────────────────┬─────────────────────────────────────┘
                               ▼
                 character-level alignment per chunk → disputes
                               ▼
   A side is rendered as "…prefix⟦3:PPO︱PPU⟧suffix…"; the LLM only returns picks
                               ▼
      code splices the choice in place (never accepts a rewritten passage)
            validation fails → retry 3x → still failing: keep A and mark both readings
                               ▼
        transcript.md (with [mm:ss]) + arbitration.md (every dispute, every outcome)
                               ▼
      tiered summary (≤8k chars in one shot; longer: map → recursive reduce) → summary.md
```

## Why this shape

A single ASR's errors are random and local (homophones, English proper nouns, digits), and two models rarely fail at the same place — across 6 test videos the character agreement was 96.1%–99.7%, so the remaining 0.3%–3.9% is exactly what a human should glance at.

Letting the LLM rewrite the whole transcript is expensive and uncontrollable. Letting it answer **A / B / my own text** per dispute is cheap, verifiable and reversible:

| Measured on a 56-minute video | value |
|---|---|
| disputes | 467 (179 substantive / 288 trivial) |
| LLM calls | 51 (batched: ≤12 disputes, never across chunks) |
| tokens | 31.2k prompt + 4.3k completion |
| corrections | 210 took B, 19 had both readings wrong (`Closer Code`/`cloud code` → `Claude Code`) |
| end-to-end | 635s (5.4x realtime): ASR 296s, arbitration 79s, summary 207s |

## Measured throughput (RTX 3080 Ti Laptop 16GB, bf16, serial)

| duration | Qwen3-ASR | Cohere Transcribe 2 | agreement | end-to-end |
|---|---|---|---|---|
| 11:47 | 37.6s (18.8x) | 27.1s (26.1x) | 99.73% | 160s |
| 12:50 | 40.2s (19.2x) | 31.3s (24.7x) | 98.04% | 168s |
| 20:45 | 56.6s (22.0x) | 46.4s (26.9x) | 98.80% | 208s |
| 28:07 | 85.0s (19.8x) | 57.7s (29.3x) | 97.43% | 337s |
| 34:35 | 93.1s (22.3x) | 64.4s (32.2x) | 97.83% | 389s |
| 56:41 | 177.4s (19.2x) | 119.2s (28.5x) | 96.08% | 635s |

Peak VRAM is ~5.0GB and ~4.8GB, so the two models **cannot be resident together**; on a 16GB card even running them in parallel is slower (99.9s parallel vs 87.4s serial), hence two processes, run one after the other.

## Quick start

This is a set of scripts, not a pip package — no `pip install -e .`. But `.venv` is not committed, so build the environments once (see [docs/setup.md](docs/setup.md) for why three are needed):

```powershell
# 1) main env (orchestration / download / arbitration / summary; no torch)
python -m venv .venv
.\.venv\Scripts\pip install -r requirements\main.txt
#    the two GPU envs must inherit a working CUDA torch — see docs/setup.md §2

# 2) fetch both model weights (~6GB; mirrors below)
.\biw fetch-models

# 3) configure the LLM (config.json is gitignored, never committed)
copy config.example.json config.json   # fill in base_url / api_key / model
.\biw config                           # self-check: models, interpreters, LLM

# 4) one URL
.\biw BV1dLsE6GEwo

# 5) several URLs, or a list file
.\biw BV1xxx BV1yyy
.\biw --list urls.txt

# 6) glossary and other subcommands
.\biw glossary --confirm PPO GRPO SFT
.\biw --help                           # all pipeline flags
```

Weights come from Hugging Face; both are Apache-2.0: `Qwen/Qwen3-ASR-1.7B`, `CohereLabs/cohere-transcribe-2.0`. If HF is unreachable, use `.\biw fetch-models --source modelscope` or `.\biw fetch-models --endpoint https://hf-mirror.com`.

`.\biw` is a wrapper around `biw.cmd` that picks `.venv\Scripts\python.exe`; on other platforms use `python biw.py ...`. Both are equivalent to `.\.venv\Scripts\python.exe scripts\pipeline.py ...`.

## Output

```
output/
├─ index.md                     index across runs (duration, disputes, accepted, agreement, time)
├─ glossary.md                   terminology (confirmed / pending)
└─ BV1xxx_p1/
   ├─ transcript.md              final transcript, per minute, with [mm:ss]
   ├─ arbitration.md             each dispute: A reading, B reading, model choice, what was used
   ├─ summary.md                 one-liner, outline, key concepts, worth rewatching, doubtful spots
   └─ meta.json                  timings, speed, VRAM, token usage, cache info
```

See [docs/example/](docs/example/) for a real (trimmed) output.

**Glossary**: humans read `output/glossary.md`, machines read `cache/glossary.json`. It does exactly two things — collect proper nouns known to be correct (fed back into Qwen's `context` and the arbitration prompt), and record **different spellings of the same word**. It deliberately does **not** unify concepts: `VLM` (vision-language model) and `vLLM` (inference server) look alike but are unrelated, so they are only listed under "look-alike pairs" with evidence, and a human decides.

```powershell
.\biw glossary --confirm PPO GRPO SFT
.\biw glossary --alias CODICE=CORDIS   # only when it really is a misreading of the same word
.\biw glossary --drop UZB SBX SVX XM   # ASR noise: Chinese heard as Latin fragments
```

## Common flags

| flag | effect |
|---|---|
| `--keep-audio always\|success\|never` | keep the cached wav afterwards (default `always`) |
| `--max-cache-gb 20` | audio cache cap, LRU eviction |
| `--no-summary` | transcript + arbitration only, no LLM summary |
| `--limit-sec 120` | process only the first N seconds (debugging) |
| `--all-pages` | download every part of a multi-part video |
| `--out dir` | different output root |
| `--domain "..."` | domain hint for arbitration and summarization |

## Docs

- [docs/setup.md](docs/setup.md) — three Python envs, model download, ffmpeg, mirrors, common errors
- [docs/agent-guide.md](docs/agent-guide.md) — **operating manual for agents**: link → run → verify → report
- [docs/architecture.md](docs/architecture.md) — chunking, alignment, the picks contract, duplication guard, tiered summarization, cost model, known limits
- [docs/example/](docs/example/) — a real (trimmed) output

## Known limits

- A homophone that **both** engines get wrong cannot be found (e.g. 会话 heard as 绘画 by both). Only the glossary or a human read-through helps; `summary.md` flags suspicious spots under "识别存疑处".
- Only Chinese + English proper nouns are validated. Other languages require changing `run_asr.py`'s `--language` / `--cohere-language` (`pipeline.py` does not forward them), and the prompts and thresholds were never tuned for English.
- Only validated on Windows with a single GPU; Linux and multi-GPU are untested.
- `pip`/`venv` and CUDA version combinations are sensitive — see docs/setup.md.

## License and disclaimer

MIT for the code, see [LICENSE](LICENSE). Model weights are not bundled; both upstream models are Apache-2.0. For personal study and note-taking only — downloaded audio/video remains the copyright of its author, do not redistribute it. When you use a third-party LLM, the transcript is sent to the provider you configure; assess compliance yourself.

Issues and PRs welcome. Before changing code, read §4 (the picks contract) and §6 (why the glossary refuses to merge similar-looking terms) of [docs/architecture.md](docs/architecture.md) — those are the two places easiest to "improve" into breakage.
