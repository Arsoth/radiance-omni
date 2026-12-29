# package_windows_zip.ps1 -- Assemble a relocatable Windows 11 x64 Radiance Omni .zip bundle + SHA256.
#
# OMNI-ONLY -- DO NOT UPSTREAM (Omni-Only: true (do not upstream))
#
# Usage:
#   pwsh -File scripts/package_windows_zip.ps1 -BuildDir build -OutputZip dist\radiance-omni-v3.4.0-win64-cpu.zip -Variant cpu
#   pwsh -File scripts/package_windows_zip.ps1 -BuildDir build -OutputZip dist\radiance-omni-v3.4.0-win64-cuda12.zip -Variant cuda12
#   pwsh -File scripts/package_windows_zip.ps1 -BuildDir build -OutputZip dist\radiance-omni-v3.4.0-win64-rocm.zip -Variant rocm

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$BuildDir,

    [Parameter(Mandatory = $true)]
    [string]$OutputZip,

    [Parameter(Mandatory = $false)]
    [ValidateSet("cpu", "cuda12", "rocm")]
    [string]$Variant = "cpu",

    [Parameter(Mandatory = $false)]
    [string]$SourceDir = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
)

$ErrorActionPreference = "Stop"

$buildRoot = (Resolve-Path $BuildDir).Path
$srcRoot = (Resolve-Path $SourceDir).Path

$outDir = Split-Path -Parent $OutputZip
if (-not [string]::IsNullOrEmpty($outDir)) {
    New-Item -ItemType Directory -Force -Path $outDir | Out-Null
}
$zipName = [System.IO.Path]::GetFileNameWithoutExtension($OutputZip)
$stageParent = Join-Path ([System.IO.Path]::GetTempPath()) ("rad-win-pkg-" + [System.Guid]::NewGuid().ToString("N"))
$stage = Join-Path $stageParent $zipName

try {
    $binDir = Join-Path $stage "bin"
    $libexecDir = Join-Path $stage "libexec\radiance"
    $shareDir = Join-Path $stage "share\radiance"
    $kernelsDir = Join-Path $shareDir "kernels"
    $quantDir = Join-Path $shareDir "quantizers"
    $archDir = Join-Path $shareDir "architectures"
    $mcpDir = Join-Path $shareDir "radiance_coproc_mcp"
    $tpDir = Join-Path $stage "third_party"

    New-Item -ItemType Directory -Force -Path `
        $binDir, $libexecDir, $kernelsDir, $quantDir, $archDir, $mcpDir, $tpDir | Out-Null

    # 1. Core executables & runtime DLLs in bin\
    $requiredExes = @("radiance.exe", "cos_exec_cli.exe", "rad-info.exe", "omni-pack.exe", "rad-schemas.exe")
    $optionalExes = @("omni-cvec.exe", "rad-convert.exe", "rad-graft-dflash2.exe", "bw_selftest.exe", "r4d_selftest.exe")
    foreach ($exe in $requiredExes) {
        $p = Join-Path $buildRoot "bin\$exe"
        if (-not (Test-Path -LiteralPath $p -PathType Leaf)) {
            throw "Missing required executable: $p"
        }
        Copy-Item -LiteralPath $p -Destination $binDir
    }
    foreach ($exe in $optionalExes) {
        $p = Join-Path $buildRoot "bin\$exe"
        if (Test-Path -LiteralPath $p -PathType Leaf) {
            Copy-Item -LiteralPath $p -Destination $binDir
        }
    }

    # Copy staged runtime DLLs (libomp.dll, cudart64_12.dll / cublas*, amdhip64_7.dll / amd_comgr.dll, etc.)
    Get-ChildItem -Path (Join-Path $buildRoot "bin") -Filter "*.dll" -File -ErrorAction SilentlyContinue | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $binDir
    }

    # Variant-specific DLL assertions (never allow missing required runtime DLLs).
    if (-not (Test-Path -LiteralPath (Join-Path $binDir "libomp.dll"))) {
        throw "Missing required staged runtime DLL: bin\libomp.dll"
    }
    if ($Variant -eq "cuda12") {
        foreach ($dll in @("cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll")) {
            if (-not (Test-Path -LiteralPath (Join-Path $binDir $dll))) {
                throw "CUDA package missing required EULA Attachment A DLL: bin\$dll"
            }
        }
    }

    # 2. Windows CLI wrappers + Python scripts + hfget.ps1
    foreach ($pair in @(
        @{ Src = (Join-Path $srcRoot "scripts\radiance-omni");        Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "win\bin\radiance-omni.cmd");    Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "tools\radiance-omni-proxy");    Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "win\bin\radiance-omni-proxy.cmd"); Dst = $binDir },
        @{ Src = (Join-Path $srcRoot "win\libexec\hfget.ps1");        Dst = $libexecDir }
    )) {
        if (-not (Test-Path -LiteralPath $pair.Src -PathType Leaf)) {
            throw "Missing required helper file: $($pair.Src)"
        }
        Copy-Item -LiteralPath $pair.Src -Destination $pair.Dst
    }

    # 3. Plugins (strictly separating runtime DLLs out of kernels\)
    $radHome = Join-Path $buildRoot "radiance_home"
    foreach ($sub in @(
        @{ From = (Join-Path $radHome "kernels");       To = $kernelsDir },
        @{ From = (Join-Path $radHome "quantizers");    To = $quantDir },
        @{ From = (Join-Path $radHome "architectures"); To = $archDir }
    )) {
        if (Test-Path -LiteralPath $sub.From -PathType Container) {
            Get-ChildItem -Path $sub.From -Filter "*.dll" -File | ForEach-Object {
                Copy-Item -LiteralPath $_.FullName -Destination $sub.To
            }
        }
    }

    # Verify non-plugin runtime DLLs never leaked into kernels\
    foreach ($forbidden in @("libomp.dll", "cudart64_12.dll", "cublasLt64_12.dll", "cublas64_12.dll", "amdhip64_7.dll")) {
        if (Test-Path -LiteralPath (Join-Path $kernelsDir $forbidden)) {
            throw "Runtime DLL must not be inside share\radiance\kernels\: $forbidden"
        }
    }
    if ($Variant -eq "cuda12" -and -not (Test-Path -LiteralPath (Join-Path $kernelsDir "libbw.dll"))) {
        throw "CUDA package missing share\radiance\kernels\libbw.dll"
    }
    if ($Variant -eq "rocm" -and -not (Test-Path -LiteralPath (Join-Path $kernelsDir "libr4d.dll"))) {
        throw "ROCm package missing share\radiance\kernels\libr4d.dll"
    }

    # 4. radiance_coproc_mcp Python package (excluding __pycache__ / tests)
    $mcpSrc = Join-Path $srcRoot "tools\radiance_coproc_mcp"
    if (Test-Path -LiteralPath $mcpSrc -PathType Container) {
        Get-ChildItem -Path $mcpSrc -Filter "*.py" -File | Where-Object { $_.Name -notlike "test_*" } | ForEach-Object {
            Copy-Item -LiteralPath $_.FullName -Destination $mcpDir
        }
    }

    # 5. License / NOTICE files
    foreach ($doc in @("LICENSE", "NOTICE")) {
        $p = Join-Path $srcRoot $doc
        if (Test-Path -LiteralPath $p -PathType Leaf) {
            Copy-Item -LiteralPath $p -Destination $stage
        }
    }
    if ($Variant -eq "cuda12" -and $env:CUDA_PATH) {
        $eula = Join-Path $env:CUDA_PATH "EULA.txt"
        if (Test-Path -LiteralPath $eula -PathType Leaf) {
            Copy-Item -LiteralPath $eula -Destination (Join-Path $tpDir "NVIDIA_CUDA_EULA.txt")
        }
    }

    # 6. Create .zip archive + .sha256 checksum
    if (Test-Path -LiteralPath $OutputZip) {
        Remove-Item -LiteralPath $OutputZip -Force
    }
    Compress-Archive -Path $stage -DestinationPath $OutputZip -CompressionLevel Optimal
    $hash = (Get-FileHash -LiteralPath $OutputZip -Algorithm SHA256).Hash.ToLowerInvariant()
    $leaf = Split-Path -Leaf $OutputZip
    [System.IO.File]::WriteAllText("$OutputZip.sha256", "$hash  $leaf`n", (New-Object System.Text.UTF8Encoding($false)))
    Write-Host "Packaged $OutputZip ($hash)"
} finally {
    if (Test-Path -LiteralPath $stageParent) {
        Remove-Item -LiteralPath $stageParent -Recurse -Force -ErrorAction SilentlyContinue
    }
}
