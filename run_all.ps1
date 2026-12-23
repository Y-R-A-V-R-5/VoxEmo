# ============================================================
# SPEECH EMOTION RECOGNITION - FULL RUN
# Baseline: rnn + mfcc-0/40/40   |   one fixed speaker split   |   seeds 42 123 26
# Safe to re-run: finished experiments are skipped.
# ============================================================
$ErrorActionPreference = "Stop"

function Invoke-Step {
    param([string]$Name, [string[]]$Arguments)
    Write-Host "`n=== $Name ===" -ForegroundColor Cyan
    & python @Arguments
    if ($LASTEXITCODE -ne 0) { Write-Host "FAILED: $Name" -ForegroundColor Red; exit $LASTEXITCODE }
}

Invoke-Step "Download datasets"   @("execute.py", "--stage", "download")
Invoke-Step "Build manifest"      @("execute.py", "--stage", "manifest")
Invoke-Step "Extract features"    @("execute.py", "--stage", "features")

# Only needed once, if you have results from the previous layout:
# Invoke-Step "Migrate old experiments (dry run)" @("migrate_experiments.py")
# Invoke-Step "Migrate old experiments"           @("migrate_experiments.py", "--apply")

Invoke-Step "Plan"                @("benchmark.py", "all", "--seeds", "42", "123", "26", "--dry-run")
Invoke-Step "All suites"          @("benchmark.py", "all", "--seeds", "42", "123", "26")

# Optional: tune the baseline architecture, then train the tuned version with 3 seeds
Invoke-Step "Optuna (rnn)"        @("tune.py", "--model", "rnn", "--trials", "50")
Invoke-Step "Tuned rnn, 3 seeds"  @("execute.py", "--stage", "all", "--experiment", "configs/experiments/tuned_rnn.yaml", "--seeds", "42", "123", "26")

Invoke-Step "Compare"             @("execute.py", "--stage", "compare")
Invoke-Step "Export for serving"  @("deploy.py", "--export")
python deploy.py --bundle deploy_bundle
