# run_sortformer.ps1 - one-shot setup and run of the Sortformer baseline on the 54 test windows.
# Creates .venv-nemo (separate from the main .venv), installs GPU torch and NeMo, tests one
# window, then runs the rest. Safe to run again: finished steps and windows are skipped.
# Everything is logged to FYP-data\main\corpus\logs\sortformer_setup_log.txt
$ErrorActionPreference = "Continue"
$repo = "D:\Overlap-Urdu FYP - Development\overlap-aware-urdu-speaker-diarization"
$log = "D:\Overlap-Urdu FYP - Development\FYP-data\main\corpus\logs\sortformer_setup_log.txt"
$py = Join-Path $repo ".venv-nemo\Scripts\python.exe"
Set-Location $repo

function Step($name, [scriptblock]$cmd) {
    "`n===== $name  ($(Get-Date -Format 'HH:mm:ss'))" | Tee-Object -FilePath $log -Append
    & $cmd 2>&1 | ForEach-Object { "$_" } | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        "===== FAILED: $name (exit code $LASTEXITCODE). Send the log to Claude." | Tee-Object -FilePath $log -Append
        exit 1
    }
}

"===== START $(Get-Date)" | Tee-Object -FilePath $log -Append
if (-not (Test-Path $py)) { Step "create .venv-nemo" { python -m venv .venv-nemo } }
Step "upgrade pip" { & $py -m pip install --upgrade pip --progress-bar off }
Step "install GPU torch" { & $py -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128 --progress-bar off }
Step "install NeMo (slow)" { & $py -m pip install "nemo_toolkit[asr]" --progress-bar off }
Step "check torch" { & $py -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())" }
Set-Location (Join-Path $repo "sourcing")
Step "test one window" { & $py sortformer_test_windows.py --limit 1 }
Step "run all windows" { & $py sortformer_test_windows.py }
"===== ALL DONE $(Get-Date)" | Tee-Object -FilePath $log -Append
