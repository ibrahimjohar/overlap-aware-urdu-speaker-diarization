# run_gpu_jobs.ps1 - the two optional GPU jobs, one after the other, logged for Claude to read.
#   1. whisper_fill_gaps.py   (main .venv)       re-transcribe the 117 bulk blocks Whisper skipped
#   2. sortformer_excerpts.py (.venv-nemo)       Sortformer on all 402 excerpts
# Each job first tries 1 item, then runs the rest. Both are resumable: if the lab closes, run this
# file again next time and finished items are skipped. Nothing existing is overwritten.
# Log: FYP-data\main\corpus\logs\gpu_jobs_log.txt
$ErrorActionPreference = "Continue"
$repo = "D:\Overlap-Urdu FYP - Development\overlap-aware-urdu-speaker-diarization"
$log = "D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus\logs\gpu_jobs_log.txt"
$py = Join-Path $repo ".venv\Scripts\python.exe"
$pyn = Join-Path $repo ".venv-nemo\Scripts\python.exe"
Set-Location (Join-Path $repo "sourcing")

function Step($name, [scriptblock]$cmd) {
    "`n===== $name  ($(Get-Date -Format 'HH:mm:ss'))" | Tee-Object -FilePath $log -Append | Out-Host
    & $cmd 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append | Out-Host
    if ($LASTEXITCODE -ne 0) {
        "===== FAILED: $name (exit code $LASTEXITCODE). Tell Claude." | Tee-Object -FilePath $log -Append | Out-Host
        return $false
    }
    return $true
}

"===== START $(Get-Date)" | Tee-Object -FilePath $log -Append | Out-Host
if (Step "gap fill: test 1" { & $py whisper_fill_gaps.py --limit 1 }) { Step "gap fill: all" { & $py whisper_fill_gaps.py } | Out-Null }
if (Step "sortformer excerpts: test 1" { & $pyn sortformer_excerpts.py --limit 1 }) { Step "sortformer excerpts: all" { & $pyn sortformer_excerpts.py } | Out-Null }
"===== ALL DONE $(Get-Date)" | Tee-Object -FilePath $log -Append | Out-Host
