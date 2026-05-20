param(
  [string]$Suite = "cwq_full_review",
  [string]$Seeds = "19960626,42,7",
  [int]$Phase1Epochs = 25,
  [int]$Phase2Epochs = 25,
  [string]$Metric = "dev_f1",
  [string]$Mode = "train-test",
  [string]$RunTagPrefix = "",
  [string]$WandbMode = "offline",
  [switch]$DumpPredictions,
  [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

$cmd = @(
  "scripts/reproduce.py",
  "suite",
  "--suite", $Suite,
  "--seeds", $Seeds,
  "--mode", $Mode,
  "--phase1-epochs", "$Phase1Epochs",
  "--phase2-epochs", "$Phase2Epochs",
  "--metric", $Metric,
  "--wandb-mode", $WandbMode
)

if ($RunTagPrefix.Trim().Length -gt 0) {
  $cmd += @("--run-tag-prefix", $RunTagPrefix)
}
if ($DumpPredictions) {
  $cmd += "--dump-predictions"
}
if ($DryRun) {
  $cmd += "--dry-run"
}

Write-Host "[run] python $($cmd -join ' ')"
python @cmd

Write-Host "[summarize] python scripts/summarize_suite.py --contains seed"
python scripts/summarize_suite.py --contains seed
