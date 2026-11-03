param(
  [Parameter(Mandatory=$true)][int]$TargetPid,
  [Parameter(Mandatory=$true)][string]$OutputPath
)
$ErrorActionPreference = "Stop"
$measurements = [System.Collections.Generic.List[object]]::new()
$errors = 0
$lastHit = [datetime]::UtcNow
for ($i=0; $i -lt 900; $i++) {
    $process = Get-Process -Id $TargetPid -ErrorAction SilentlyContinue
    if (-not $process) { break }
    try {
        $c = Get-Counter -Counter '\GPU Process Memory(*)\Dedicated Usage' -MaxSamples 1 -ErrorAction Stop
        $matched = @($c.CounterSamples | Where-Object {
            $_.Path -match "(?i)pid_$($TargetPid)_.*\\Dedicated Usage$"
        })
        $total = ($matched | Measure-Object -Property CookedValue -Sum).Sum
        if ($null -eq $total) { $total = 0 }
        $measurements.Add([pscustomobject]@{
            timestamp_utc = [datetime]::UtcNow.ToString("o")
            dedicated_bytes = [int64]$total
            matched_instances = [int]$matched.Count
        })
        if ($matched.Count -gt 0) { $lastHit=[datetime]::UtcNow }
    } catch {
        $errors++
    }
    Start-Sleep -Milliseconds 150
}
$peak = 0
if ($measurements.Count -gt 0) {
    $peak = [int64](($measurements | Measure-Object -Property dedicated_bytes -Maximum).Maximum)
}
$report = [pscustomobject]@{
    schema = "rudy.rml16.windows-wddm-pdh-gpu-process-memory.v1"
    pid = $TargetPid
    source = "\\GPU Process Memory(*)\\Dedicated Usage"
    sample_count = $measurements.Count
    sample_max_dedicated_bytes = $peak
    samples_with_matched_instances = @($measurements | Where-Object { $_.matched_instances -gt 0 }).Count
    errors = $errors
    strict_instantaneous_process_peak_certified = $false
    all_gpu_allocations_attributed = $false
    sampled_only = $true
    samples = @($measurements)
}
$report | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath $OutputPath -Encoding UTF8
Write-Output "RML16_WDDM_PID=$TargetPid SAMPLES=$($measurements.Count) PEAK=$peak ERRORS=$errors"
