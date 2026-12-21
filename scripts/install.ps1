param(
    [Uri] $Archive = "https://github.com/dashw00d/jimmy/releases/latest/download/jimmy-x86_64-pc-windows-msvc.zip",
    [string] $InstallDir = (Join-Path $env:LOCALAPPDATA "Programs\Jimmy"),
    [switch] $NoPath
)
$ErrorActionPreference = "Stop"
$work = Join-Path ([System.IO.Path]::GetTempPath()) ("jimmy-" + [Guid]::NewGuid().ToString())
try {
    New-Item -ItemType Directory -Path $work | Out-Null
    $zip = Join-Path $work "jimmy.zip"
    $sum = Join-Path $work "checksum"
    Write-Host "Downloading $Archive..."
    Invoke-WebRequest -Uri $Archive -OutFile $zip
    Invoke-WebRequest -Uri ($Archive.AbsoluteUri + ".sha256") -OutFile $sum
    $expected = (((Get-Content -LiteralPath $sum -TotalCount 1) -split '\s+')[0]).ToLowerInvariant()
    $actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash.ToLowerInvariant()
    if (-not $expected -or $actual -ne $expected) { throw "Jimmy archive checksum mismatch" }
    $unpacked = Join-Path $work "archive"
    Expand-Archive -LiteralPath $zip -DestinationPath $unpacked
    New-Item -Force -ItemType Directory -Path $InstallDir | Out-Null
    $destination = Join-Path $InstallDir "jimmy.exe"
    if (Test-Path -LiteralPath $destination) {
        $old = "$destination.old"
        if (Test-Path -LiteralPath $old) { Remove-Item -Force -LiteralPath $old }
        Move-Item -Force -LiteralPath $destination -Destination $old
    }
    Copy-Item -Force -LiteralPath (Join-Path $unpacked "jimmy.exe") -Destination $destination
    if (-not $NoPath) {
        $userPath = [Environment]::GetEnvironmentVariable("Path", "User")
        $parts = @()
        if ($userPath) { $parts = $userPath -split ';' | Where-Object { $_ -ne '' } }
        if ($parts -notcontains $InstallDir) {
            [Environment]::SetEnvironmentVariable("Path", (($parts + $InstallDir) -join ';'), "User")
        }
    }
    Write-Host "Installed Jimmy to $destination"
    Write-Host "Run 'jimmy plaud' to launch (voice models download automatically on first run) or 'jimmy update' to check for updates."
    Write-Output $destination
} finally {
    if (Test-Path -LiteralPath $work) { Remove-Item -LiteralPath $work -Recurse -Force }
}
