param(
    [int]$Port = 8765,
    [switch]$AllowDownload
)
# Run from any working directory. The workspace cache stays git-ignored.
$projectRoot = Split-Path -Parent $PSScriptRoot
$arguments = @((Join-Path $PSScriptRoot 'test_system.py'), '--port', $Port,
    '--cache-dir', (Join-Path $projectRoot '.cache/huggingface'))
if ($AllowDownload) { $arguments += '--allow-download' }
$localPython = Join-Path $projectRoot '.venv/Scripts/python.exe'
if (Test-Path -LiteralPath $localPython) { & $localPython @arguments }
else { & python @arguments }
exit $LASTEXITCODE
