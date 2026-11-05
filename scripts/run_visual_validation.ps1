param(
    [Parameter(Mandatory=$true)][string]$Python,
    [Parameter(Mandatory=$true)][string]$Bundle,
    [Parameter(Mandatory=$true)][string]$DataDir,
    [Parameter(Mandatory=$true)][ValidatePattern('^[A-Za-z0-9_-]+$')][string]$RunId,
    [switch]$SmokeOnly
)

$ErrorActionPreference = 'Stop'
$taskRepo = Split-Path -Parent $PSScriptRoot
$taskRoot = Join-Path $taskRepo ('outputs\multimodal_visual\' + $RunId)
if (Test-Path -LiteralPath $taskRoot) {
    throw 'Output exists. Choose a new RunId. No previous results will be overwritten.'
}
$taskPython = (Resolve-Path -LiteralPath $Python).Path
$taskBundle = (Resolve-Path -LiteralPath $Bundle).Path
$taskData = (Resolve-Path -LiteralPath $DataDir).Path
$env:HF_HUB_OFFLINE = '1'
$env:TRANSFORMERS_OFFLINE = '1'
$env:OMP_NUM_THREADS = '4'
$env:MKL_NUM_THREADS = '4'
New-Item -ItemType Directory -Path $taskRoot | Out-Null
Push-Location $taskRepo
try {
    $taskCommon = @('-X','utf8','-m','scripts.evaluate_visual_handoff',
                    '--bundle',$taskBundle,'--data',$taskData,'--device','cpu')
    & $taskPython @taskCommon --out (Join-Path $taskRoot 'check_only') --check-only 2>&1 |
        Tee-Object -FilePath (Join-Path $taskRoot 'preflight.log')
    if ($LASTEXITCODE -ne 0) { throw 'Asset verification failed. No evaluation started.' }
    & $taskPython @taskCommon --out (Join-Path $taskRoot 'smoke') --limit 8 2>&1 |
        Tee-Object -FilePath (Join-Path $taskRoot 'smoke.log')
    if ($LASTEXITCODE -ne 0) { throw 'Smoke failed. Full validation was not started.' }
    if (-not $SmokeOnly) {
        & $taskPython @taskCommon --out (Join-Path $taskRoot 'validation') 2>&1 |
            Tee-Object -FilePath (Join-Path $taskRoot 'validation.log')
        if ($LASTEXITCODE -ne 0) { throw 'Validation stopped. Inspect its manifest and clean-reference check.' }
    }
    Write-Output ('Results: ' + $taskRoot)
}
finally { Pop-Location }
