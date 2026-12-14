param([string]$ExtensionPath)
$ErrorActionPreference = 'Stop'
try {
    if (-not $ExtensionPath) {
        if (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'scripts\forge_ai_prompt.py') -PathType Leaf) { $ExtensionPath = $PSScriptRoot }
        else { $ExtensionPath = Read-Host 'Path to forge-ai-prompt extension (close Forge first)' }
    }
    $ExtensionPath = $ExtensionPath.Trim().Trim('"')
    if (-not $ExtensionPath) { throw 'No folder selected.' }
    $root = (Get-Item -LiteralPath $ExtensionPath).FullName
    $webui = Split-Path -Parent (Split-Path -Parent $root)
    $python = Join-Path $webui 'venv\Scripts\python.exe'
    if (Test-Path -LiteralPath $python -PathType Leaf) {
        & $python (Join-Path $PSScriptRoot 'apply_patch.py') $root
    } else {
        $launcher = Get-Command py.exe -ErrorAction SilentlyContinue
        if ($launcher) { & $launcher.Source -3 (Join-Path $PSScriptRoot 'apply_patch.py') $root }
        else {
            $launcher = Get-Command python.exe -ErrorAction SilentlyContinue
            if (-not $launcher) { throw 'Python not found. Use an existing Forge installation with its venv.' }
            & $launcher.Source (Join-Path $PSScriptRoot 'apply_patch.py') $root
        }
    }
    exit $LASTEXITCODE
} catch { Write-Host $_.Exception.Message -ForegroundColor Red; exit 1 }
