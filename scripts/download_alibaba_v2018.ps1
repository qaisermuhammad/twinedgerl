# Download the two Alibaba cluster-trace-v2018 files this study needs, verify
# their SHA-256 checksums and extract them into data/alibaba_traces/.
#
#   powershell -ExecutionPolicy Bypass -File scripts\download_alibaba_v2018.ps1
#
# Uses curl.exe and tar.exe, both built into Windows 10 (1803) and later.
# Source and checksums: https://github.com/alibaba/clusterdata/blob/master/cluster-trace-v2018/trace_2018.md
$ErrorActionPreference = "Stop"

$Base = "http://aliopentrace.oss-cn-beijing.aliyuncs.com/v2018Traces"
$Root = Split-Path -Parent $PSScriptRoot
$Dest = Join-Path $Root "data\alibaba_traces"
New-Item -ItemType Directory -Force -Path $Dest | Out-Null

$Files = [ordered]@{
    "machine_meta.tar.gz" = "b5b1b786b22cd413a3674b8f2ebfb2f02fac991c95df537f363ef2797c8f6d55"   # ~92 KB
    "batch_task.tar.gz"   = "7c4b32361bd1ec2083647a8f52a6854a03bc125ca5c202652316c499fbf978c6"   # ~125 MB
}

foreach ($name in $Files.Keys) {
    $archive = Join-Path $Dest $name
    Write-Host "Downloading $name ..."
    curl.exe -L --fail --retry 5 -C - -o $archive "$Base/$name"
    if ($LASTEXITCODE -ne 0) { throw "Download failed: $name" }

    $hash = (Get-FileHash -Algorithm SHA256 $archive).Hash.ToLower()
    if ($hash -ne $Files[$name]) { throw "Checksum mismatch for $name (got $hash). Delete it and retry." }
    Write-Host "  sha256 OK"

    tar.exe -xzf $archive -C $Dest
    if ($LASTEXITCODE -ne 0) { throw "Extraction failed: $name" }
}

foreach ($csv in "batch_task.csv", "machine_meta.csv") {
    if (-not (Test-Path (Join-Path $Dest $csv))) { throw "$csv not found in $Dest after extraction" }
}
Write-Host "[OK] Raw trace files are in $Dest. Next: python scripts/prepare_data.py"
