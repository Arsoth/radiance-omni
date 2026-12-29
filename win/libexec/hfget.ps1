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
# Note: path-level reparse-point checks guard against pre-existing symlinks/junctions in the
# destination tree, but cannot eliminate kernel-level TOCTOU against a concurrent same-user attacker.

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

if ($Repo -notmatch '\A[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*\z' -or $Repo.Contains("..")) {
    Write-Err "hfget: invalid repo-id '$Repo'"
    exit 2
}

if ([string]::IsNullOrWhiteSpace($Revision)) {
    $Revision = "main"
}
if ($Revision -notmatch '\A[A-Za-z0-9._/-]+\z' -or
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
# Normalize relative paths against PowerShell $PWD (not .NET Environment.CurrentDirectory).
$Dest = $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($Dest)

$hfToken = $env:HF_TOKEN
if (-not [string]::IsNullOrEmpty($hfToken)) {
    if ($hfToken -match '[\x00-\x1F\x7F"\\]') {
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
        [switch]$CaptureStdOut
    )
    $psi = New-Object System.Diagnostics.ProcessStartInfo
    $psi.FileName = $curlExe
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = [bool]$CaptureStdOut
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    if ($CaptureStdOut) {
        $psi.StandardOutputEncoding = [System.Text.Encoding]::UTF8
    }
    $psi.StandardErrorEncoding = [System.Text.Encoding]::UTF8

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
            $cfgBytes = [System.Text.Encoding]::ASCII.GetBytes("header = `"Authorization: Bearer $hfToken`"`n")
            try {
                $proc.StandardInput.BaseStream.Write($cfgBytes, 0, $cfgBytes.Length)
                $proc.StandardInput.BaseStream.Flush()
            } catch [System.IO.IOException] {
                # Ignore broken pipe if curl exited early; ExitCode reflects the real failure.
            }
        }
        try { $proc.StandardInput.Close() } catch {}
        $stderrTask = $proc.StandardError.ReadToEndAsync()
        $stdout = if ($CaptureStdOut) { $proc.StandardOutput.ReadToEnd() } else { "" }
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
    # Note: in PowerShell, '\' is literal (backtick is the escape char); reject single backslash!
    if ($PathStr.Contains('\') -or $PathStr.Contains(':')) { return $false }
    if ($PathStr -match '[\x00-\x1F\x7F#?<>|"*]') { return $false }
    $segs = $PathStr -split '[\\/]'
    foreach ($seg in $segs) {
        if ($seg.Length -eq 0 -or $seg -eq "." -or $seg -eq "..") { return $false }
        if ($seg.EndsWith(".") -or $seg.EndsWith(" ")) { return $false }
        if ($seg -match '(?i)\A\.hfget-manifest(\.|\z)') { return $false }
        if ($seg -match '(?i)\A(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(\.|\z)') { return $false }
    }
    return $true
}

function Test-IsReparsePoint([string]$FullPath) {
    # Inspect link attributes directly without following (catches dangling symlinks on PS 5.1!).
    try {
        $attrs = [System.IO.File]::GetAttributes($FullPath)
        return (($attrs -band [System.IO.FileAttributes]::ReparsePoint) -ne 0)
    } catch [System.IO.FileNotFoundException], [System.IO.DirectoryNotFoundException] {
        return $false
    } catch {
        return $true
    }
}

function Test-PathInsideRoot([string]$CandidatePath, [string]$RootPath) {
    $fullRoot = [System.IO.Path]::GetFullPath($RootPath).TrimEnd('\', '/') + '\'
    $fullCand = [System.IO.Path]::GetFullPath($CandidatePath)
    return $fullCand.StartsWith($fullRoot, [System.StringComparison]::OrdinalIgnoreCase)
}

function Test-ValidNextHfApiUrl([string]$UrlStr) {
    if ([string]::IsNullOrWhiteSpace($UrlStr)) { return $false }
    if ($UrlStr -match '[\x00-\x1F\x7F\s]') { return $false }
    [System.Uri]$u = $null
    if (-not [System.Uri]::TryCreate($UrlStr, [System.UriKind]::Absolute, [ref]$u)) { return $false }
    if ($u.Scheme -ne "https") { return $false }
    if (-not $u.Host.Equals("huggingface.co", [System.StringComparison]::OrdinalIgnoreCase)) { return $false }
    if (-not $u.IsDefaultPort) { return $false }
    if (-not [string]::IsNullOrEmpty($u.UserInfo)) { return $false }
    if (-not $u.AbsolutePath.StartsWith("/api/models/")) { return $false }
    return $true
}

function Get-AvailableFreeSpaceBytes([string]$DirPath) {
    try {
        if (-not ("RadWinDiskSpace" -as [type])) {
            Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class RadWinDiskSpace {
    [DllImport("kernel32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    public static extern bool GetDiskFreeSpaceExW(
        string lpDirectoryName,
        out ulong lpFreeBytesAvailableToCaller,
        out ulong lpTotalNumberOfBytes,
        out ulong lpTotalNumberOfFreeBytes);
}
"@
        }
        [uint64]$avail = 0
        [uint64]$total = 0
        [uint64]$free  = 0
        if ([RadWinDiskSpace]::GetDiskFreeSpaceExW($DirPath, [ref]$avail, [ref]$total, [ref]$free)) {
            if ($avail -gt [uint64][int64]::MaxValue) { return [int64]::MaxValue }
            return [int64]$avail
        }
    } catch {
    }
    return $null
}

function Read-ManifestMap([string]$ManifestPath) {
    $map = @{}
    if (Test-IsReparsePoint $ManifestPath) {
        Write-Err "hfget: refusing to read symlink/reparse-point manifest '$ManifestPath'"
        exit 1
    }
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

function Parse-NextLinkFromFinalResponse([string]$HdrFilePath) {
    if (-not (Test-Path -LiteralPath $HdrFilePath -PathType Leaf)) { return $null }
    $lines = [System.IO.File]::ReadAllLines($HdrFilePath)
    $startIdx = 0
    for ($i = 0; $i -lt $lines.Length; $i++) {
        if ($lines[$i] -match '^HTTP/\d') { $startIdx = $i }
    }
    for ($i = $startIdx; $i -lt $lines.Length; $i++) {
        $hLine = $lines[$i]
        if ($hLine -match '^(?i)link:\s*(.+)$') {
            $val = $Matches[1]
            if ($val -match '(?:^|,)\s*<([^>\s]+)>\s*;[^,]*\brel="next"') {
                return $Matches[1]
            }
        }
    }
    return $null
}

Write-Host "hfget: listing $Repo@$Revision"

$apiUrl = "https://huggingface.co/api/models/$Repo/tree/$Revision`?recursive=true&expand=true"
$allItems = New-Object System.Collections.Generic.List[object]
$page = 0

while (-not [string]::IsNullOrEmpty($apiUrl)) {
    $hdrFile = Join-Path ([System.IO.Path]::GetTempPath()) ("hfhdr-" + [System.Guid]::NewGuid().ToString("N") + ".tmp")
    try {
        $res = Invoke-HfCurl -CaptureStdOut -CurlArgs @("-sSL", "--fail-with-body", "-D", $hdrFile, "--", $apiUrl)
        $jsonOk = $false
        $parsed = $null
        $trimmed = if ($null -ne $res.StdOut) { $res.StdOut.TrimStart() } else { "" }
        if ($trimmed.Length -gt 0) {
            try {
                $parsed = $res.StdOut | ConvertFrom-Json
                $jsonOk = $true
            } catch {
                $jsonOk = $false
            }
        }
        $isArray = $jsonOk -and $trimmed.StartsWith("[")
        if ($res.ExitCode -ne 0 -or -not $isArray) {
            Write-Err "hfget: listing $Repo@$Revision failed (curl exit $($res.ExitCode))"
            if ($parsed -and $parsed.error) { Write-Err "hfget: $($parsed.error)" }
            elseif ($parsed -and $parsed.message) { Write-Err "hfget: $($parsed.message)" }
            Write-Err "hfget: a gated or private repo needs HF_TOKEN in the environment"
            exit 3
        }
        if ($null -ne $parsed) {
            foreach ($entry in @($parsed)) {
                $allItems.Add($entry)
            }
        }

        $nextUrl = Parse-NextLinkFromFinalResponse $hdrFile
        if (-not [string]::IsNullOrEmpty($nextUrl)) {
            if (-not (Test-ValidNextHfApiUrl $nextUrl)) {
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

$haveSafetensors = @($fileItems | Where-Object { ([string]$_.path).EndsWith(".safetensors") }).Count -gt 0
$selected = New-Object System.Collections.Generic.List[object]
$seenCaseInsensitive = New-Object 'System.Collections.Generic.HashSet[string]' ([System.StringComparer]::OrdinalIgnoreCase)

foreach ($f in $fileItems) {
    $p = [string]$f.path
    if ($haveSafetensors) {
        if ($p -match '\.(bin|msgpack|h5|onnx|onnx_data|gguf|rad)$' -or
            $p -match '(^|/)(pytorch_model|consolidated)[^/]*\.pth$') {
            continue
        }
    }
    if (-not $seenCaseInsensitive.Add($p)) {
        Write-Err "hfget: refusing case-colliding file path '$p' on Windows filesystem"
        exit 1
    }
    if ($null -eq $f.size) {
        Write-Err "hfget: listing entry '$p' is missing size"
        exit 1
    }
    [int64]$sz = 0
    if (-not [int64]::TryParse([string]$f.size, [ref]$sz) -or $sz -lt 0) {
        Write-Err "hfget: listing entry '$p' has invalid size '$($f.size)'"
        exit 1
    }
    $lfsOid = if ($f.lfs -and $f.lfs.oid) { [string]$f.lfs.oid } else { "" }
    if (-not [string]::IsNullOrEmpty($lfsOid) -and $lfsOid -notmatch '\A(sha256:)?[0-9a-fA-F]{64}\z') {
        Write-Err "hfget: listing entry '$p' has malformed LFS oid"
        exit 1
    }
    $gitOid = if ($f.oid) { [string]$f.oid } else { "" }
    if (-not [string]::IsNullOrEmpty($gitOid) -and $gitOid -notmatch '\A[0-9a-fA-F]{40,64}\z') {
        $gitOid = ""
    }
    $contentKey = if ($lfsOid) { $lfsOid } elseif ($gitOid) { "git:${gitOid}:${sz}" } else { [string]$sz }
    $selected.Add([PSCustomObject]@{
        Path = $p
        Size = $sz
        Oid  = $lfsOid
        Key  = $contentKey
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
    if ((Test-Path -LiteralPath $outPath -PathType Leaf) -and -not (Test-IsReparsePoint $outPath)) {
        $cur = (Get-Item -LiteralPath $outPath -Force).Length
    }
    $rec = if ($oldManifest.ContainsKey($item.Path)) { $oldManifest[$item.Path] } else { "" }
    if ($cur -gt $item.Size -or (-not [string]::IsNullOrEmpty($rec) -and $rec -ne $item.Key)) {
        $cur = 0
    }
    if ($cur -lt $item.Size) {
        $todoBytes += ($item.Size - $cur)
    }
}

$freeBytes = Get-AvailableFreeSpaceBytes $Dest
$needGib = [math]::Round($totalBytes / 1073741824.0, 1)
$todoGib = [math]::Round($todoBytes / 1073741824.0, 1)
Write-Host ("hfget: {0} file(s), {1:F1} GiB -> {2}" -f $selected.Count, $needGib, $Dest)
if ($haveSafetensors) {
    Write-Host "hfget: safetensors present, pickle weight formats skipped"
}
if ($null -ne $freeBytes) {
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
        if (-not (Test-PathInsideRoot $outPath $Dest)) {
            Write-Err "hfget: refusing path escaping destination '$outPath'"
            exit 1
        }

        $segs = $item.Path.Split("/")
        $chk = $Dest
        for ($i = 0; $i -lt $segs.Count - 1; $i++) {
            $chk = Join-Path $chk $segs[$i]
            if (Test-IsReparsePoint $chk) {
                Write-Err "hfget: refusing to traverse reparse point '$chk'"
                exit 1
            }
        }
        if (Test-IsReparsePoint $outPath) {
            Write-Err "hfget: refusing to write through reparse point '$outPath'"
            exit 1
        }
        if (Test-Path -LiteralPath $outPath -PathType Container) {
            Write-Err "hfget: target path '$outPath' is a directory"
            exit 1
        }

        $rec = if ($oldManifest.ContainsKey($item.Path)) { $oldManifest[$item.Path] } else { "" }
        $exists = Test-Path -LiteralPath $outPath -PathType Leaf
        $localSize = if ($exists) { (Get-Item -LiteralPath $outPath -Force).Length } else { -1 }

        if ($exists -and $localSize -eq $item.Size) {
            $contentMatches = (-not [string]::IsNullOrEmpty($rec) -and $rec -eq $item.Key)
            if (-not $contentMatches -and [string]::IsNullOrEmpty($rec)) {
                if (-not [string]::IsNullOrEmpty($item.Oid)) {
                    $expectedHash = ($item.Oid -replace '^sha256:', '').ToLowerInvariant()
                    $actualHash = (Get-FileHash -LiteralPath $outPath -Algorithm SHA256).Hash.ToLowerInvariant()
                    $contentMatches = ($actualHash -eq $expectedHash)
                } else {
                    $contentMatches = $true
                }
            }
            if ($contentMatches) {
                Write-Host "  = $($item.Path)"
                $manLines.Add("$($item.Key)`t$($item.Path)")
                continue
            }
            Remove-Item -LiteralPath $outPath -Force
            $exists = $false
            $localSize = -1
            Write-Host "  ~ $($item.Path) (same size, content mismatch; redownloading)"
        } elseif ($exists -and ($localSize -gt $item.Size -or (-not [string]::IsNullOrEmpty($rec) -and $rec -ne $item.Key))) {
            # Prevent HTTP 416 wedge or curl -C - splicing of old + new revisions!
            Remove-Item -LiteralPath $outPath -Force
            $exists = $false
            $localSize = -1
            Write-Host "  ~ $($item.Path) (stale/oversized local file; starting fresh)"
        } elseif ($exists -and $localSize -gt 0) {
            Write-Host "  + $($item.Path) (resuming at $localSize of $($item.Size))"
        } else {
            Write-Host "  > $($item.Path)"
        }

        $parentDir = Split-Path -Parent $outPath
        if (-not [string]::IsNullOrEmpty($parentDir)) {
            New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
            # Re-verify destination and intermediate dirs after directory creation.
            if (Test-IsReparsePoint $Dest) {
                Write-Err "hfget: destination became a reparse point '$Dest'"
                exit 1
            }
            $chk2 = $Dest
            for ($i = 0; $i -lt $segs.Count - 1; $i++) {
                $chk2 = Join-Path $chk2 $segs[$i]
                if (Test-IsReparsePoint $chk2) {
                    Write-Err "hfget: refusing to traverse reparse point '$chk2'"
                    exit 1
                }
            }
        }
        if (Test-IsReparsePoint $outPath) {
            Write-Err "hfget: refusing to write through reparse point '$outPath'"
            exit 1
        }

        $encodedPath = ($segs | ForEach-Object { [System.Uri]::EscapeDataString($_) }) -join "/"
        $url = "https://huggingface.co/$Repo/resolve/$Revision/$encodedPath"
        $curlArgs = @("-sSL", "--fail", "--retry", "5", "--retry-delay", "5", "--retry-all-errors")
        if ($exists -and $localSize -gt 0 -and $localSize -lt $item.Size) {
            $curlArgs += @("-C", "-")
        }
        $curlArgs += @("-o", $outPath, "--", $url)

        $dl = Invoke-HfCurl -CurlArgs $curlArgs
        if ($dl.ExitCode -ne 0) {
            Write-Err "hfget: failed to fetch $($item.Path) (curl exit $($dl.ExitCode)): $($dl.StdErr)"
            exit 1
        }
        $gotSize = (Get-Item -LiteralPath $outPath -Force).Length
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

    if (Test-IsReparsePoint $manifestPath) {
        Write-Err "hfget: refusing to overwrite reparse-point manifest '$manifestPath'"
        exit 1
    }
    [System.IO.File]::WriteAllLines($manTmp, $manLines, (New-Object System.Text.UTF8Encoding($false)))
    if (Test-Path -LiteralPath $manifestPath -PathType Leaf) {
        [System.IO.File]::Replace($manTmp, $manifestPath, $null)
    } else {
        Move-Item -LiteralPath $manTmp -Destination $manifestPath -Force
    }
    Write-Host "hfget: complete -> $Dest"
    exit 0
} catch {
    Write-Err "hfget: incomplete -- $($_.Exception.Message)"
    if (Test-Path -LiteralPath $manTmp) { Remove-Item -LiteralPath $manTmp -Force -ErrorAction SilentlyContinue }
    exit 1
}
