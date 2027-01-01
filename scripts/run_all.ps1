param(
    [string[]]$Samples = @(),
    [double]$Limit = 0,
    [int]$BatchSize = 4
)

# 批量跑：对每个样本依次跑 Qwen3-ASR、Cohere Transcribe 2，再生成对比报告。
# 用法：
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Samples samples\talk_BV1aK2UzxEdd.wav -Limit 300

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$scripts = Join-Path $root "scripts"
$out = Join-Path $root "out"

$env:PYTHONPATH = $scripts
$env:USE_HUB_KERNELS = "0"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
# 从 IDE 终端启动时可能残留 3.12 的 PYTHONHOME，子进程用 3.13 会 SRE 模块不匹配
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONSTARTUP -ErrorAction SilentlyContinue

$pyCpu = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $pyCpu)) { $pyCpu = "python" }

# 两个模型解释器统一从 config.json 读，避免和 pipeline.py 走两套路径
$readPath = "import sys; sys.path.insert(0, r'$scripts'); from config import python_for; print(python_for(sys.argv[1]))"
$pyQwen = & $pyCpu -c $readPath qwen
$pyCohere = & $pyCpu -c $readPath cohere

if ($Samples.Count -eq 0) {
    $Samples = Get-ChildItem (Join-Path $root "samples") -Filter *.wav | ForEach-Object { $_.FullName }
}

$limitArg = if ($Limit -gt 0) { @("--limit", "$Limit") } else { @() }
$tagSuffix = if ($Limit -gt 0) { "_head$([int]$Limit)s" } else { "" }

foreach ($sample in $Samples) {
    $stem = [IO.Path]::GetFileNameWithoutExtension($sample)
    Write-Host "=== $stem ===" -ForegroundColor Cyan

    & $pyQwen "$scripts\run_asr.py" --model qwen --audio $sample --batch-size $BatchSize @limitArg
    & $pyCohere "$scripts\run_asr.py" --model cohere --audio $sample --batch-size $BatchSize @limitArg
    & $pyCpu "$scripts\compare.py" (Join-Path $out "qwen_$stem$tagSuffix.json") (Join-Path $out "cohere_$stem$tagSuffix.json") --out $out
}
