param (
    [string]$Target
)

if ([string]::IsNullOrWhiteSpace($Target)) {
    $Target = "llm"
}

# 1. Check if real Python is installed (ignoring the Windows Store alias stub)
$PythonCmd = Get-Command python -ErrorAction SilentlyContinue
if (-not $PythonCmd -or $PythonCmd.Source -like "*WindowsApps*") {
    Write-Host "Python not found. Installing Python 3.13 via winget..." -ForegroundColor Yellow
    winget install --id Python.Python.3.13 --exact --silent --accept-package-agreements --accept-source-agreements

    # Reload PATH into the current PowerShell session so 'python' works immediately
    $env:Path = [System.Environment]::GetEnvironmentVariable("Path", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("Path", "User")
}

# 2. Optional: Install Python packages if a requirements.txt sits next to run.ps1
$ReqPath = Join-Path -Path $PSScriptRoot -ChildPath "requirements.txt"
if (Test-Path $ReqPath) {
    python -m pip install --quiet -r $ReqPath
}

# 3. Run shell.py keeping the current working directory
$ScriptPath = Join-Path -Path $PSScriptRoot -ChildPath "shell.py"
python $ScriptPath $Target
