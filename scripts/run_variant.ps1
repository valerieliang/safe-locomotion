# Train one variant with one seed, log the run, and sweep the final checkpoint.
#
# Usage (repo root, Isaac Lab venv active):
#   .\scripts\run_variant.ps1 -Variant HardGate -Seed 0
#   .\scripts\run_variant.ps1 -Variant Baseline -Seed 1 -MaxIterations 15000
#   .\scripts\run_variant.ps1 -Variant HardGate -Seed 0 -Smoke        # 2-iteration smoke test, no logging/sweep
#
# Seeds: 0,1,2,... for training. Seed 1234567 is reserved for the held-out eval terrain: never train with it.
# Output: logs\rsl_rl\safeloco_g1_<variant>_v1\<run>\ ; runs\runs.csv row ; outputs\sweeps\<Variant>_s<Seed>.csv
param(
    [Parameter(Mandatory = $true)][ValidateSet("Baseline", "RewardPenalty", "HardGate", "SoftScore", "Adaptive")][string]$Variant,
    [Parameter(Mandatory = $true)][int]$Seed,
    [int]$MaxIterations = 0,
    [switch]$Smoke
)
$ErrorActionPreference = "Stop"
if ($Seed -eq 1234567) { throw "Seed 1234567 is reserved for the eval terrain." }
$task = "SafeLoco-G1-$Variant-v1"
$expDir = "logs\rsl_rl\safeloco_g1_$($Variant.ToLower())_v1"

$trainArgs = @("scripts\rsl_rl\train.py", "--headless", "--task", $task, "--seed", $Seed, "--run_name", "$($Variant.ToLower())_seed$Seed")
if ($Smoke) { $trainArgs += @("--max_iterations", 2) }
elseif ($MaxIterations -gt 0) { $trainArgs += @("--max_iterations", $MaxIterations) }
python @trainArgs
if ($LASTEXITCODE -ne 0) { throw "training failed" }
if ($Smoke) { Write-Host "[smoke] OK: $task trained 2 iterations. Check Curriculum/terrain_levels/* appear in the log."; exit 0 }

$run = Get-ChildItem $expDir -Directory | Sort-Object LastWriteTime | Select-Object -Last 1
$ckpt = Get-ChildItem $run.FullName -Filter "model_*.pt" | Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1
Write-Host "[run] $($run.FullName)  final checkpoint: $($ckpt.Name)"

# record the run BEFORE touching any code (see README)
python scripts\log_run.py --variant $Variant --run_dir $run.FullName

# quick capability / safety sweep on the final checkpoint (all rows of stairs and ramp, flat once)
New-Item -ItemType Directory -Force outputs\sweeps | Out-Null
python scripts\row_sweep.py --task $task --headless --checkpoint $ckpt.FullName --csv "outputs\sweeps\$($Variant)_s$Seed.csv"
