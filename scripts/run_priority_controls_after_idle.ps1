param(
  [int]$MaxGpuMemoryMiB = 3000,
  [int]$PollSeconds = 300,
  [int]$Seed = 19960626
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
$LogDir = Join-Path $RepoRoot "logs\queued_controls"
New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
$TranscriptPath = Join-Path $LogDir ("priority_controls_after_idle_" + (Get-Date -Format "yyyyMMdd_HHmmss") + ".log")
Start-Transcript -Path $TranscriptPath -Force | Out-Null

function Get-GpuMemoryUsedMiB {
  try {
    $raw = & nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>$null
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($raw)) { return 999999 }
    return [int]($raw | Select-Object -First 1)
  } catch {
    return 999999
  }
}

function Wait-GpuIdle {
  while ($true) {
    $used = Get-GpuMemoryUsedMiB
    Write-Host ("[{0}] GPU memory used: {1} MiB" -f (Get-Date), $used)
    if ($used -le $MaxGpuMemoryMiB) { return }
    Start-Sleep -Seconds $PollSeconds
  }
}

function Has-Phase2Checkpoint {
  param([string]$Experiment)
  $dir = Join-Path $RepoRoot ("trm_agent\ckpt\cwq_trm_hier6_rearev_Dplus_phase2_" + $Experiment + "_seed" + $Seed)
  if (-not (Test-Path -LiteralPath $dir)) { return $false }
  $ckpts = Get-ChildItem -LiteralPath $dir -Filter "model_ep*.pt" -File -ErrorAction SilentlyContinue
  return (($ckpts | Measure-Object).Count -gt 0)
}

function Run-Experiment {
  param([string]$Experiment)
  if (Has-Phase2Checkpoint -Experiment $Experiment) {
    Write-Host "[skip] Existing phase2 checkpoint found for $Experiment seed=$Seed"
    return
  }
  Wait-GpuIdle
  Set-Location $RepoRoot
  Write-Host "[train] $Experiment seed=$Seed"
  python scripts/reproduce.py train --experiment $Experiment --seed $Seed
  Write-Host "[test] $Experiment seed=$Seed"
  python scripts/reproduce.py test-best --experiment $Experiment --seed $Seed --metric dev_f1 --dump-predictions
}

Run-Experiment -Experiment "cwq_dplus_strict_wide_nolatent_r6i3_25x25"
Run-Experiment -Experiment "cwq_dplus_resetz_r6i3_25x25"

Write-Host "[summarize]"
python scripts/summarize_suite.py --contains seed

Stop-Transcript | Out-Null
