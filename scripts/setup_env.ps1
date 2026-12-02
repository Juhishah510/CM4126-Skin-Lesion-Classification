# PowerShell script to set up Python virtual environment and install dependencies

$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot

# Create virtual environment in .venv if it does not exist
if (-Not (Test-Path ".venv")) {
    python -m venv .venv
    Write-Host "Created virtual environment at .venv"
}

# Activate the virtual environment
$activateScript = ".venv\Scripts\Activate.ps1"
if (Test-Path $activateScript) {
    & $activateScript
    Write-Host "Activated virtual environment"
} else {
    Write-Error "Activation script not found. Ensure Python is installed and in PATH."
    exit 1
}

# Upgrade pip
python -m pip install --upgrade pip

# Install required packages
if (Test-Path "requirements.txt") {
    python -m pip install -r requirements.txt
    Write-Host "Installed dependencies from requirements.txt"
} else {
    Write-Error "requirements.txt not found."
    exit 1
}

Write-Host "Setup complete. Use .venv\Scripts\activate (or .\.venv\Scripts\activate) to activate the environment."

