param(
    [Parameter(Mandatory=$true)]
    [ValidatePattern('^[A-Za-z0-9_-]+$')]
    [string]$RunId,
    [string]$DataDir = ''
)
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
if (-not $DataDir) { $DataDir = Split-Path -Parent $projectRoot }
$pythonExe = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Project virtual environment is missing.' }
if (-not (Test-Path -LiteralPath (Join-Path $DataDir 'train/metadata.csv'))) { throw 'DataDir must contain train/metadata.csv.' }
Push-Location $projectRoot
try {
    $featureDir = "features/$RunId"
    $evidenceDir = "outputs/reproduction/$RunId"
    foreach ($target in @($featureDir, $evidenceDir, "outputs/image/$RunId", "checkpoints/image/$RunId")) {
        if (Test-Path -LiteralPath $target) { throw "Existing output: $target. Choose a new RunId." }
    }
    $env:MEMOTION_DATA_DIR = (Resolve-Path -LiteralPath $DataDir).Path
    $env:HF_HOME = Join-Path $projectRoot 'hf_cache'
    $env:PYTHONUTF8 = '1'
    function Invoke-ReproductionStep {
        param([string]$Name, [string[]]$StepArgs)
        & $pythonExe scripts/run_logged.py --log-dir "$evidenceDir/logs" --name $Name -- python @StepArgs
        if ($LASTEXITCODE -ne 0) { throw "Step $Name failed; inspect its log." }
    }
    Invoke-ReproductionStep '01_environment' @('-m', 'scripts.show_environment')
    Invoke-ReproductionStep '02_packages' @('-m','pip','freeze')
    Invoke-ReproductionStep '03_dataset' @('-m','scripts.verify_dataset')
    Invoke-ReproductionStep '04_features' @('-m','src.image.extract_features','--splits','train','validation','--out_dir',$featureDir,'--batch_size','64')
    Invoke-ReproductionStep '05_shared_checkpoint' @('-m','src.image.evaluate','--run_id','20261001_clip_vitb32_seed42','--features_dir',$featureDir,'--out_dir',"$evidenceDir/checkpoint_validation")
    Invoke-ReproductionStep '06_train' @('-m','src.image.train','--features_dir',$featureDir,'--run_id',$RunId)
    Invoke-ReproductionStep '07_verify_shared' @('-m','scripts.verify_predictions',"$evidenceDir/checkpoint_validation/predictions_validation.csv")
    Invoke-ReproductionStep '08_verify_training' @('-m','scripts.verify_predictions',"outputs/image/$RunId/predictions_validation.csv")
    Invoke-ReproductionStep '09_reload_checkpoint' @('-m','src.image.evaluate','--run_id',$RunId,'--features_dir',$featureDir)
    Invoke-ReproductionStep '10_compare_independent_training' @('-m','scripts.verify_reproduction','--reference_metrics','outputs/image/20261001_clip_vitb32_seed42/metrics_validation.json','--candidate_metrics',"outputs/image/$RunId/metrics_validation.json")
    Invoke-ReproductionStep '11_compare_checkpoint_reload' @('-m','scripts.verify_reproduction','--reference_metrics',"outputs/image/$RunId/metrics_validation.json",'--candidate_metrics',"outputs/image/$RunId/reeval/metrics_validation.json",'--tolerance','0','--reference_predictions',"outputs/image/$RunId/predictions_validation.csv",'--candidate_predictions',"outputs/image/$RunId/reeval/predictions_validation.csv")
    Write-Output "Finished. Results: outputs/image/$RunId ; evidence: $evidenceDir"
}
finally { Pop-Location }
