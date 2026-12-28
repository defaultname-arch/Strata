param(
    [switch]$Clean,
    [switch]$ConfigureOnly,
    [string]$RocmPath = "",
    [string]$Arch = "gfx1201",
    [int]$Jobs = [Environment]::ProcessorCount
)
$ErrorActionPreference = "Stop"

# 1. Locate ROCm HIP SDK (param -> env:ROCM_PATH -> Python _rocm_sdk_devel -> C:\Program Files\AMD\ROCm)
function Find-RocmSdk {
    param([string]$Hint)
    $candidates = @()
    if ($Hint) { $candidates += $Hint }
    if ($env:ROCM_PATH) { $candidates += $env:ROCM_PATH }
    $rocmSdkCmd = Get-Command rocm-sdk -ErrorAction SilentlyContinue
    if ($rocmSdkCmd) {
        try {
            $sdkRoot = & $rocmSdkCmd.Source path --root 2>$null
            if ($LASTEXITCODE -eq 0 -and $sdkRoot) { $candidates += $sdkRoot.Trim() }
        } catch {}
    }
    try {
        $pyPath = & python -c "import pathlib, site; print('\n'.join(str(pathlib.Path(p)/'_rocm_sdk_devel') for p in site.getsitepackages()))" 2>$null
        if ($LASTEXITCODE -eq 0 -and $pyPath) {
            foreach ($line in ($pyPath -split "`r?`n")) { if ($line.Trim()) { $candidates += $line.Trim() } }
        }
    } catch {}
    $pyLocal = Join-Path $env:LOCALAPPDATA "Programs\Python"
    if (Test-Path $pyLocal) {
        $candidates += (Get-ChildItem $pyLocal -Directory | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName "Lib\site-packages\_rocm_sdk_devel" })
    }
    $amdBase = "C:\Program Files\AMD\ROCm"
    if (Test-Path $amdBase) {
        $candidates += (Get-ChildItem $amdBase -Directory | Sort-Object Name -Descending | ForEach-Object { $_.FullName })
    }
    foreach ($c in $candidates) {
        if ($c -and (Test-Path (Join-Path $c "lib\llvm\bin\clang++.exe"))) {
            return (Resolve-Path $c).Path
        }
    }
    throw "ROCm SDK with clang++.exe not found. Pass -RocmPath <dir> or install the Python _rocm_sdk_devel package."
}

# 2. Locate MSVC toolchain + Ninja (prefer VS 2022 / MSVC 14.4x for ROCm Clang HIP <cmath> compatibility)
function Find-VsInstall {
    foreach ($root in @(${env:ProgramFiles(x86)}, $env:ProgramFiles)) {
        foreach ($ed in @("BuildTools", "Community", "Professional", "Enterprise")) {
            $p = Join-Path $root "Microsoft Visual Studio\2022\$ed"
            if (Test-Path (Join-Path $p "VC\Tools\MSVC")) { return $p }
        }
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $found = & $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath 2>$null
        if ($LASTEXITCODE -eq 0 -and $found) { return $found.Trim() }
    }
    throw "Visual Studio 2022 C++ Build Tools (MSVC) not found."
}

$rocm = Find-RocmSdk -Hint $RocmPath
$vsRoot = Find-VsInstall
$msvc = (Get-ChildItem (Join-Path $vsRoot "VC\Tools\MSVC") -Directory | Sort-Object Name -Descending | Select-Object -First 1).FullName
if (-not $msvc) { throw "MSVC toolset folder not found under $vsRoot\VC\Tools\MSVC" }

$kits = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10"
$kitVer = (Get-ChildItem (Join-Path $kits "Include") -Directory | Where-Object { $_.Name -match '^\d+\.\d+\.\d+\.\d+$' } | Sort-Object Name -Descending | Select-Object -First 1).Name
if (-not $kitVer) { throw "Windows 10/11 SDK not found under $kits\Include" }

$ninjaCmd = Get-Command ninja -ErrorAction SilentlyContinue
$ninjaDir = if ($ninjaCmd) {
    Split-Path $ninjaCmd.Source -Parent
} else {
    $vsNinja = Join-Path $vsRoot "Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja"
    if (Test-Path (Join-Path $vsNinja "ninja.exe")) { $vsNinja } else { throw "ninja.exe not found. Install Ninja or VS CMake tools." }
}

$repoRoot = $PSScriptRoot
$src = Join-Path $repoRoot "engine\src\glimmer"
$bld = Join-Path $repoRoot ("build-" + $Arch)

$rocmFwd = $rocm -replace '\\','/'
$kitsFwd = $kits -replace '\\','/'

Write-Host "[build_gfx1201] Arch     : $Arch"
Write-Host "[build_gfx1201] ROCm SDK : $rocm"
Write-Host "[build_gfx1201] MSVC     : $msvc"
Write-Host "[build_gfx1201] WinSDK   : $kitVer"
Write-Host "[build_gfx1201] BuildDir : $bld"

$env:ROCM_PATH = $rocmFwd
$env:HIP_PATH = $rocmFwd
$env:HIP_PLATFORM = "amd"
$env:INCLUDE = "$msvc\include;$kits\Include\$kitVer\ucrt;$kits\Include\$kitVer\um;$kits\Include\$kitVer\shared;$kits\Include\$kitVer\winrt;$kits\Include\$kitVer\cppwinrt"
$env:LIB = "$msvc\lib\x64;$kits\Lib\$kitVer\ucrt\x64;$kits\Lib\$kitVer\um\x64"
$env:PATH = "$rocm\bin;$rocm\lib\llvm\bin;$msvc\bin\Hostx64\x64;$kits\bin\$kitVer\x64;$ninjaDir;$env:PATH"

if ($Clean -and (Test-Path $bld)) {
    Remove-Item -Recurse -Force $bld
}

if (-not (Test-Path (Join-Path $bld "build.ninja"))) {
    & cmake -G Ninja -S $src -B $bld `
        -DCMAKE_BUILD_TYPE=Release `
        -DSTRATA_ENABLE_HIP=ON `
        -DHIP_PLATFORM=amd `
        "-DCMAKE_HIP_ARCHITECTURES=$Arch" `
        -DSTRATA_BUILD_TESTS=OFF `
        "-DCMAKE_PREFIX_PATH=$rocmFwd" `
        "-DCMAKE_CXX_COMPILER=$rocmFwd/lib/llvm/bin/clang++.exe" `
        "-DCMAKE_HIP_COMPILER=$rocmFwd/lib/llvm/bin/clang++.exe" `
        "-DCMAKE_HIP_FLAGS=--rocm-path=$rocmFwd --rocm-device-lib-path=$rocmFwd/lib/llvm/amdgcn/bitcode" `
        "-DCMAKE_RC_COMPILER=$kitsFwd/bin/$kitVer/x64/rc.exe"
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not $ConfigureOnly) {
    & cmake --build $bld --target strata-glimmer -j $Jobs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
