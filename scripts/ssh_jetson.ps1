<#
.SYNOPSIS
    Run a command on an NVIDIA Jetson Orin Nano Super over SSH using OpenSSH key-based auth.
.EXAMPLE
    $env:JETSON_SSH_TARGET = "user@<jetson-ip>"
    .\scripts\ssh_jetson.ps1 "nvidia-smi; free -h"
#>
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [string]$Command,
    [string]$Target = $env:JETSON_SSH_TARGET
)

$ErrorActionPreference = "Stop"
if (-not $Target) {
    throw "Set -Target 'user@<jetson-ip>' or `$env:JETSON_SSH_TARGET before running this script."
}

& ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new $Target $Command
exit $LASTEXITCODE
