# Run several seeds headless, plus one clean run.
# site_demo.py -> logs\site_runs.csv, route_demo.py -> logs\routes_v2.csv, mission_demo.py -> logs\missions.csv
# Usage:  & "E:\NVIDIA Isaac Sim\site-autonomy\run_batch.ps1" -Seeds 1,2,3,4,5 -Extra "--fence"
#         & "E:\NVIDIA Isaac Sim\site-autonomy\run_batch.ps1" -Script route_demo.py
param([int[]]$Seeds = @(1, 2, 3, 4, 5), [string]$Script = "site_demo.py", [string]$Extra = "")
$isaac = "C:\isaacsim\isaac-sim-standalone-6.2.0-windows-x86_64"
$path = Join-Path $PSScriptRoot $Script
$extraArgs = if ($Extra) { $Extra.Split(" ") } else { @() }
Push-Location $isaac
& .\python.bat $path --headless --no_barrier @extraArgs
foreach ($s in $Seeds) {
    Write-Host "=== seed $s ==="
    & .\python.bat $path --headless --seed $s @extraArgs
}
Pop-Location
Write-Host "Done. See $PSScriptRoot\logs"
