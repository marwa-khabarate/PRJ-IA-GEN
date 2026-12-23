param([string]$Pdf = (Join-Path $env:USERPROFILE 'Downloads/attention is all you need.pdf'))

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONUTF8 = '1'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    uv venv --python 3.12
    if ($LASTEXITCODE -ne 0) { throw 'Création de la venv Python impossible.' }
}
uv pip install --python $python -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation des dépendances impossible.' }

$logs = Join-Path $PSScriptRoot 'artifacts/runlogs'
New-Item -Path $logs -ItemType Directory -Force | Out-Null

function Wait-Port([int]$Port, [string]$Name, $Child) {
    $deadline = (Get-Date).AddSeconds(150)
    do {
        if ($Child.HasExited) { throw "$Name a quitté. Lire les journaux dans $logs." }
        if (Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue) { return }
        Start-Sleep -Seconds 2
    } while ((Get-Date) -lt $deadline)
    throw "$Name ne répond pas sur le port $Port. Lire les journaux dans $logs."
}

function Start-LocalService([int]$Port, [string]$Name, [string]$Expected, [string[]]$Command) {
    $listener = Get-NetTCPConnection -State Listen -LocalPort $Port -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($listener) {
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
        if ($owner.CommandLine -notlike "*$Expected*") { throw "Le port $Port est déjà utilisé." }
        return
    }
    $child = Start-Process -FilePath $python -ArgumentList $Command -WorkingDirectory $PSScriptRoot `
        -WindowStyle Hidden -PassThru -RedirectStandardOutput (Join-Path $logs "$Name.out") `
        -RedirectStandardError (Join-Path $logs "$Name.err")
    Wait-Port $Port $Name $child
}

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) { throw 'Ollama est requis.' }
if (-not (Get-NetTCPConnection -State Listen -LocalPort 11434 -ErrorAction SilentlyContinue)) {
    $ollama = Start-Process -FilePath (Get-Command ollama).Source -ArgumentList 'serve' -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logs 'ollama.out') -RedirectStandardError (Join-Path $logs 'ollama.err')
    Wait-Port 11434 'Ollama' $ollama
}
$models = ollama list
if ($LASTEXITCODE -ne 0) { throw 'Connexion à Ollama impossible.' }
$requiredModels = @('qwen2.5:1.5b', 'qwen3-vl:2b-instruct')
if ($env:MAINTIDOC_EMBED_MODEL -and $env:MAINTIDOC_EMBED_MODEL -ne 'minilm-multilingual') {
    $requiredModels += $env:MAINTIDOC_EMBED_MODEL
}
foreach ($model in $requiredModels) {
    if (-not ($models | Select-String -SimpleMatch $model)) {
        ollama pull $model
        if ($LASTEXITCODE -ne 0) { throw "Téléchargement impossible pour $model." }
    }
}

& $python bootstrap_demo.py --pdf $Pdf
if ($LASTEXITCODE -ne 0) { throw 'Préparation des index impossible.' }
Start-LocalService 8765 'sav-mcp' 'sav_mcp.py' @('sav_mcp.py')
Start-LocalService 8766 'maintenance-mcp' 'maintenance_mcp.py' @('maintenance_mcp.py')
Start-LocalService 8768 'api' 'maintenance_api:app' @('-m', 'uvicorn', 'maintenance_api:app', '--host', '127.0.0.1', '--port', '8768')
Start-LocalService 8502 'web' 'streamlit run app.py' @('-m', 'streamlit', 'run', 'app.py')
Write-Output 'MaintiDoc est disponible sur http://127.0.0.1:8502 et son API sur http://127.0.0.1:8768/docs.'
