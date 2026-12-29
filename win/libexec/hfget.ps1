# hfget.ps1 -- Native Windows PowerShell Hugging Face repo fetcher (zero bash/jq dependency).
#
# Usage:
#   powershell.exe -NoProfile -ExecutionPolicy Bypass -File hfget.ps1 <repo-id> [dest-dir] [revision]
#
# Matches scripts/hfget.sh exit codes & security invariants:
#   Exit 0: complete (writes <dest>\.hfget-manifest atomically only when every file arrived).
#   Exit 3: nothing on disk was changed (hub unreachable, empty listing, or insufficient free space),
#           so a complete earlier copy remains intact.
#   Exit 2: invalid CLI arguments / invalid HF_TOKEN.
#   Exit 1: security refusal or incomplete transfer (re-run to resume).
#
# Uses built-in Windows System32\curl.exe (HTTPS-only, config via stdin so HF_TOKEN never appears
# in process argv) + PowerShell ConvertFrom-Json + Get-FileHash -Algorithm SHA256.

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [string]$Repo,
    [Parameter(Position = 1)]
    [string]$Dest,
    [Parameter(Position = 2)]
    [string]$Revision = "main"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

function Write-Err([string]$Msg) {
    [Console]::Error.WriteLine($Msg)
}

if ([string]::IsNullOrWhiteSpace($Repo)) {
    Write-Err "usage: hfget.ps1 <repo-id> [dest-dir] [revision]"
    exit 2
}

if ($Repo -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$' -or $Repo.Contains("..")) {
    Write-Err "hfget: invalid repo-id '$Repo'"
    exit 2
}

if ([string]::IsNullOrWhiteSpace($Revision)) {
    $Revision = "main"
}
if ($Revision -notmatch '^[A-Za-z0-9._/-]+$' -or
    $Revision.StartsWith("/") -or $Revision.EndsWith("/") -or
    $Revision -eq "." -or $Revision -eq ".." -or
    $Revision.Contains("..")) {
    Write-Err "hfget: invalid revision '$Revision'"
    exit 2
}

if ([string]::IsNullOrWhiteSpace($Dest)) {
    $homeDir = if ($env:USERPROFILE) { $env:USERPROFILE } else { [Environment]::GetFolderPath("UserProfile") }
    $Dest = Join-Path (Join-Path $homeDir "models") ($Repo -replace '/', '\')
}

$hfToken = $env:HF_TOKEN
if (-not [string]::IsNullOrEmpty($hfToken)) {
    if ($hfToken -match '["\\\r\n]') {
        Write-Err "hfget: HF_TOKEN contains invalid characters"
        exit 2
    }
}

# Locate trusted Windows System32\curl.exe first to avoid CWD hijacking.
$curlExe = $null
if (-not [string]::IsNullOrWhiteSpace($env:RADIANCE_CURL_BIN) -and (Test-Path -LiteralPath $env:RADIANCE_CURL_BIN -PathType Leaf)) {
    $curlExe = $env:RADIANCE_CURL_BIN
}
if (-not $curlExe) {
    $sysCurl = Join-Path ([Environment]::GetFolderPath("System")) "curl.exe"
    if (Test-Path -LiteralPath $sysCurl -PathType Leaf) {
        $curlExe = $sysCurl
    } else {
        $cmd = Get-Command curl.exe -ErrorAction SilentlyContinue
        if ($cmd) { $curlExe = $cmd.Source }
    }
}
if (-not $curlExe) {
    Write-Err "hfget: curl.exe is required"
    exit 2
}

function Invoke-HfCurl {
    param(
        [string[]]$CurlArgs,
        [string]$OutBodyPath = $null
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $curlExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = ($null -eq $OutBodyPath)
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true

    $allArgs = New-Object System.Collections.Generic.List[string]
    $allArgs.Add("--proto")
    $allArgs.Add("=https")
    $allArgs.Add("--proto-redir")
    $allArgs.Add("=https")
    $allArgs.Add("--globoff")
    if (-not [string]::IsNullOrEmpty($hfToken)) {
        $allArgs.Add("-K")
        $allArgs.Add("-")
    }
    foreach ($a in $CurlArgs) { $allArgs.Add($a) }

    # Quote arguments cleanly for Win32 command line.
    $quoted = foreach ($a in $allArgs) {
        if ($a -match '[\s"]') {
            '"' + ($a -replace '(\\*)"', '$1$1\"' -replace '(\\+)$', '$1$1') + '"'
        } elseif ($a.Length -eq 0) {
            '""'
        } else {
            $a
        }
    }
    $psi.Arguments = [string]::Join(" ", $quoted)

    $proc = New-Object System.Diagnostics.Process
    $proc.StartInfo = $psi
    [void]$proc.Start()
    try {
        if (-not [string]::IsNullOrEmpty($hfToken)) {
            $proc.StandardInput.Write("header = `"Authorization: Bearer $hfToken`"`n")
        }
        $proc.StandardInput.Close()
        $stderrTask = $proc.StandardError.ReadToEndAsync()
        $stdout = if ($psi.RedirectStandardOutput) { $proc.StandardOutput.ReadToEnd() } else { "" }
        $stderr = $stderrTask.GetAwaiter().GetResult()
        $proc.WaitForExit()
        return [PSCustomObject]@{
            ExitCode = $proc.ExitCode
            StdOut   = $stdout
            StdErr   = $stderr
        }
    } finally {
        $proc.Dispose()
    }
}

function Test-SafeRepoFilePath([string]$PathStr) {
    if ([string]::IsNullOrEmpty($PathStr)) { return $false }
    if ($PathStr.StartsWith("/") -or $PathStr.EndsWith("/")) { return $false }
    if ($PathStr.Contains("\") -or $PathStr.Contains(":")) { return $false }
    if ($PathStr -match '[\x00-\x1F\x7F#?]') { return $false }
    $segs = $PathStr.Split("/")
    foreach ($seg in $segs) {
        if ($seg.Length -eq 0 -or $seg -eq "." -or $seg -eq "..") { return $false }
        if ($seg -eq ".hfget-manifest" -or $seg.StartsWith(".hfget-manifest.")) { return $false }
    }
    return $true
}

function Test-IsReparsePoint([string]$FullPath) {
    if (-not (Test-Path -LiteralPath $FullPath)) { return $false }
    $item = Get-Item -LiteralPath $FullPath -Force
    return (($item.Attributes -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
}

function Read-ManifestMap([string]$ManifestPath) {
    $map = @{}
    if (Test-Path -LiteralPath $ManifestPath -PathType Leaf) {
        foreach ($line in [System.IO.File]::ReadAllLines($ManifestPath)) {
            $tab = $line.IndexOf("`t")
            if ($tab -gt 0 -and $tab + 1 -lt $line.Length) {
                $k = $line.Substring(0, $tab)
                $p = $line.Substring($tab + 1)
                if (-not $map.ContainsKey($p)) { $map[$p] = $k }
            }
        }
    }
    return $map
}

Write-Host "hfget: listing $Repo@$Revision"

$apiUrl = "https://huggingface.co/api/models/$Repo/tree/$Revision`?recursive=true&expand=true"
$allItems = New-Object System.Collections.Generic.List[object]
$page = 0

while (-not [string]::IsNullOrEmpty($apiUrl)) {
    $hdrFile = Join-Path ([System.IO.Path]::GetTempPath()) ("hfhdr-" + [System.Guid]::NewGuid().ToString("N") + ".tmp")
    try {
        $res = Invoke-HfCurl -CurlArgs @("-sSL", "--fail-with-body", "-D", $hdrFile, "--", $apiUrl)
        $parsed = $null
        if (-not [string]::IsNullOrWhiteSpace($res.StdOut)) {
            try {
                $parsed = $res.StdOut | ConvertFrom-Json
            } catch {
                $parsed = $null
            }
        }
        $isArray = ($null -ne $parsed) -and (
            ($parsed -is [System.Array]) -or
            ($res.StdOut.TrimStart().StartsWith("["))
        )
        if ($res.ExitCode -ne 0 -or -not $isArray) {
            Write-Err "hfget: listing $Repo@$Revision failed (curl exit $($res.ExitCode))"
            if ($parsed -and $parsed.error) { Write-Err "hfget: $($parsed.error)" }
            elseif ($parsed -and $parsed.message) { Write-Err "hfget: $($parsed.message)" }
            Write-Err "hfget: a gated or private repo needs HF_TOKEN in the environment"
            exit 3
        }
        foreach ($entry in @($parsed)) {
            $allItems.Add($entry)
        }

        $nextUrl = $null
        if (Test-Path -LiteralPath $hdrFile -PathType Leaf) {
            foreach ($hLine in [System.IO.File]::ReadAllLines($hdrFile)) {
                if ($hLine -match '^[Ll]ink:\s*<([^>]+)>;\s*rel="next"') {
                    $nextUrl = $Matches[1]
                    break
                }
            }
        }
        if (-not [string]::IsNullOrEmpty($nextUrl)) {
            if (-not $nextUrl.StartsWith("https://huggingface.co/")) {
                Write-Err "hfget: refusing pagination Link to non-HuggingFace URL"
                exit 1
            }
        }
        $apiUrl = $nextUrl
        $page += 1
        if ($page -gt 200) {
            Write-Err "hfget: listing did not terminate after 200 pages"
            exit 1
        }
    } finally {
        if (Test-Path -LiteralPath $hdrFile) { Remove-Item -LiteralPath $hdrFile -Force -ErrorAction SilentlyContinue }
    }
}

Write-Host "hfget: $page page(s) of listing"

$fileItems = @($allItems | Where-Object { $_.type -eq "file" })
$badPaths = @()
foreach ($f in $fileItems) {
    if (-not (Test-SafeRepoFilePath ([string]$f.path))) {
        $badPaths += [string]$f.path
    }
}
if ($badPaths.Count -gt 0) {
    Write-Err ("hfget: the listing names '" + ($badPaths -join ", ") + "', which does not land inside the destination")
    exit 1
}

$haveSafetensors = ($fileItems | Where-Object { ([string]$_.path).EndsWith(".safetensors") }).Count -gt 0
$selected = New-Object System.Collections.Generic.List[object]
foreach ($f in $fileItems) {
    $p = [string]$f.path
    if ($haveSafetensors) {
        if ($p -match '\.(bin|msgpack|h5|onnx|onnx_data|gguf|rad)$' -or
            $p -match '(^|/)(pytorch_model|consolidated)[^/]*\.pth$') {
            continue
        }
    }
    $sz = [int64]$f.size
    $oid = if ($f.lfs -and $f.lfs.oid) { [string]$f.lfs.oid } else { "" }
    $selected.Add([PSCustomObject]@{
        Path = $p
        Size = $sz
        Oid  = $oid
        Key  = if ($oid) { $oid } else { [string]$sz }
    })
}

if ($selected.Count -eq 0) {
    Write-Err "hfget: the listing has no files"
    exit 3
}

if (Test-IsReparsePoint $Dest) {
    Write-Err "hfget: refusing to write into symlink/reparse-point destination '$Dest'"
    exit 1
}
New-Item -ItemType Directory -Force -Path $Dest | Out-Null
if (Test-IsReparsePoint $Dest) {
    Write-Err "hfget: refusing to write into symlink/reparse-point destination '$Dest'"
    exit 1
}

$manifestPath = Join-Path $Dest ".hfget-manifest"
$oldManifest = Read-ManifestMap $manifestPath

[int64]$totalBytes = 0
[int64]$todoBytes = 0
foreach ($item in $selected) {
    $totalBytes += $item.Size
    $outPath = Join-Path $Dest ($item.Path -replace '/', '\')
    [int64]$cur = 0
    if (Test-Path -LiteralPath $outPath -PathType Leaf) {
        $cur = (Get-Item -LiteralPath $outPath).Length
    }
    if ($cur -eq $item.Size -and $oldManifest.ContainsKey($item.Path)) {
        if ($oldManifest[$item.Path] -ne $item.Key) { $cur = 0 }
    }
    if ($cur -lt $item.Size) {
        $todoBytes += ($item.Size - $cur)
    }
}

$rootPath = [System.IO.Path]::GetPathRoot([System.IO.Path]::GetFullPath($Dest))
[int64]$freeBytes = [int64]::MaxValue
$haveFree = $false
if ($rootPath -match '^[A-Za-z]:\\?$') {
    try {
        $driveInfo = New-Object System.IO.DriveInfo($rootPath)
        $freeBytes = $driveInfo.AvailableFreeSpace
        $haveFree = $true
    } catch {
        $haveFree = $false
    }
}

$needGib = [math]::Round($totalBytes / 1073741824.0, 1)
$todoGib = [math]::Round($todoBytes / 1073741824.0, 1)
Write-Host ("hfget: {0} file(s), {1:F1} GiB -> {2}" -f $selected.Count, $needGib, $Dest)
if ($haveSafetensors) {
    Write-Host "hfget: safetensors present, pickle weight formats skipped"
}
if ($haveFree) {
    $freeGib = [math]::Round($freeBytes / 1073741824.0, 1)
    Write-Host ("hfget: {0:F1} GiB to fetch, {1:F1} GiB free on destination" -f $todoGib, $freeGib)
    if ($todoBytes -gt $freeBytes) {
        Write-Err "hfget: THE DOWNLOAD DOES NOT FIT"
        exit 3
    }
} else {
    Write-Host ("hfget: {0:F1} GiB to fetch" -f $todoGib)
}

$manTmp = Join-Path $Dest (".hfget-manifest." + [System.Guid]::NewGuid().ToString("N"))
$manLines = New-Object System.Collections.Generic.List[string]

try {
    foreach ($item in $selected) {
        $relWin = $item.Path -replace '/', '\'
        $outPath = Join-Path $Dest $relWin

        # Refuse symlink/reparse points along intermediate directories and target file.
        $chk = $Dest
        $segs = $item.Path.Split("/")
        for ($i = 0; $i -lt $segs.Count - 1; $i++) {
            $chk = Join-Path $chk $segs[$i]
            if (Test-IsReparsePoint $chk) {
                Write-Err "hfget: refusing to traverse reparse point '$chk'"
                exit 1
            }
        }

        $rec = if ($oldManifest.ContainsKey($item.Path)) { $oldManifest[$item.Path] } else { "" }
        $exists = Test-Path -LiteralPath $outPath -PathType Leaf
        if ($exists -and (Test-IsReparsePoint $outPath)) {
            Write-Err "hfget: refusing to write through reparse point '$outPath'"
            exit 1
        }
        $localSize = if ($exists) { (Get-Item -LiteralPath $outPath).Length } else { -1 }

        if ($exists -and $localSize -eq $item.Size) {
            if ([string]::IsNullOrEmpty($rec) -or $rec -eq $item.Key) {
                Write-Host "  = $($item.Path)"
                $manLines.Add("$($item.Key)`t$($item.Path)")
                continue
            }
            Remove-Item -LiteralPath $outPath -Force
            Write-Host "  ~ $($item.Path) (same size, new content)"
        } elseif ($exists) {
            Write-Host "  + $($item.Path) (resuming at $localSize of $($item.Size))"
        } else {
            Write-Host "  > $($item.Path)"
        }

        $parentDir = Split-Path -Parent $outPath
        if (-not [string]::IsNullOrEmpty($parentDir)) {
            New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
        }
        if (Test-IsReparsePoint $outPath) {
            Write-Err "hfget: refusing to write through reparse point '$outPath'"
            exit 1
        }

        $url = "https://huggingface.co/$Repo/resolve/$Revision/$($item.Path)"
        $dl = Invoke-HfCurl -OutBodyPath $outPath -CurlArgs @(
            "-sSL", "--fail", "--retry", "5", "--retry-delay", "5", "--retry-all-errors",
            "-C", "-", "-o", $outPath, "--", $url
        )
        if ($dl.ExitCode -ne 0) {
            Write-Err "hfget: failed to fetch $($item.Path) (curl exit $($dl.ExitCode)): $($dl.StdErr)"
            exit 1
        }
        $gotSize = (Get-Item -LiteralPath $outPath).Length
        if ($gotSize -ne $item.Size) {
            Write-Err "hfget: $($item.Path) is $gotSize bytes, listing says $($item.Size)"
            exit 1
        }
        if (-not [string]::IsNullOrEmpty($item.Oid)) {
            $expectedHash = ($item.Oid -replace '^sha256:', '').ToLowerInvariant()
            $actualHash = (Get-FileHash -LiteralPath $outPath -Algorithm SHA256).Hash.ToLowerInvariant()
            if ($actualHash -ne $expectedHash) {
                Write-Err "hfget: $($item.Path) hashes to $actualHash, the listing claims $expectedHash"
                Remove-Item -LiteralPath $outPath -Force -ErrorAction SilentlyContinue
                exit 1
            }
        }
        $manLines.Add("$($item.Key)`t$($item.Path)")
    }

    [System.IO.File]::WriteAllLines($manTmp, $manLines, (New-Object System.Text.UTF8Encoding($false)))
    Move-Item -LiteralPath $manTmp -Destination $manifestPath -Force
    Write-Host "hfget: complete -> $Dest"
    exit 0
} catch {
    Write-Err "hfget: incomplete -- $($_.Exception.Message)"
    if (Test-Path -LiteralPath $manTmp) { Remove-Item -LiteralPath $manTmp -Force -ErrorAction SilentlyContinue }
    exit 1
}
