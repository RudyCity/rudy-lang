# E27 approximate CPU-constrained real-model smoke test on Windows.
# Affinity is NOT equivalent to a cloud 4-vCPU quota or an 8-GiB RAM limit.
param(
    [ValidateSet('single','hamlet')]
    [string] $Forward = 'hamlet',
    [string] $Executable = 'build/lfm3_f0_profile/Release/rudy_test.exe',
    [string] $OutputPrefix = 'docs/audits/2026-11-02-rudy-e27-affinity4-hamlet'
)
$ErrorActionPreference = 'Stop'
$root = (Get-Location).Path
$exe = [System.IO.Path]::GetFullPath((Join-Path $root $Executable))
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) { throw 'Rudy test executable not found' }
if (-not (Test-Path -LiteralPath (Join-Path $root 'models/ggml-model-i2_s.gguf'))) { throw 'Real model fixture missing' }

$env:RUDY_NATIVE_INFERENCE_PART='forward'
$env:RUDY_NATIVE_FORWARD_PART=$Forward
$env:RUDY_BITNET_EXPERIMENTAL_FULLBLOCK_F32='1'
$env:RUDY_BITNET_EXPERIMENTAL_PARALLEL_F32='4'
$env:RUDY_BITNET_PARALLEL_CPU_BUDGET='4'
$prefix = [System.IO.Path]::GetFullPath((Join-Path $root $OutputPrefix))
$directory = [System.IO.Path]::GetDirectoryName($prefix)
New-Item -ItemType Directory -Path $directory -Force | Out-Null
$outLog = "$prefix.stdout.log"
$errLog = "$prefix.stderr.log"
$start = [System.Diagnostics.Stopwatch]::StartNew()
$startInfo = New-Object System.Diagnostics.ProcessStartInfo
$startInfo.FileName = $exe
$startInfo.Arguments = 'testNativeInferenceSuite'
$startInfo.WorkingDirectory = $root
$startInfo.UseShellExecute = $false
$startInfo.RedirectStandardOutput = $true
$startInfo.RedirectStandardError = $true
$p = [System.Diagnostics.Process]::Start($startInfo)
$stdoutTask = $p.StandardOutput.ReadToEndAsync()
$stderrTask = $p.StandardError.ReadToEndAsync()
try {
    # Affinity mask 0b1111: first four logical CPUs.
    $p.ProcessorAffinity = [IntPtr]15
    $peakWorkingSet = 0L
    $timedOut = $false
    $deadline = 210000
    while (-not $p.WaitForExit(250)) {
        $p.Refresh()
        if ($p.WorkingSet64 -gt $peakWorkingSet) { $peakWorkingSet = $p.WorkingSet64 }
        if ($start.ElapsedMilliseconds -gt $deadline) {
            $timedOut = $true
            $p.Kill()
            break
        }
    }
    $p.WaitForExit()
    $p.Refresh()
    if ($p.PeakWorkingSet64 -gt $peakWorkingSet) { $peakWorkingSet = $p.PeakWorkingSet64 }
    $exitCode = [int]$p.ExitCode
    $outText = $stdoutTask.GetAwaiter().GetResult()
    $errText = $stderrTask.GetAwaiter().GetResult()
    [System.IO.File]::WriteAllText($outLog, $outText)
    [System.IO.File]::WriteAllText($errLog, $errText)
    $start.Stop()
    $logText = $outText + $errText
    $expectedMarker = if ($Forward -eq 'hamlet') { '[R8-E25] PASS forward subset=hamlet' } else { '[R8-E25] PASS forward subset=single' }
    $pass = (-not $timedOut) -and $exitCode -eq 0 -and $logText.Contains($expectedMarker) -and $logText.Contains('Overall Result    : ALL 1 TEST SUITES PASSED SUCCESSFULLY') -and (-not $logText.Contains('[SKIP]'))
    $record = [ordered]@{
        status = if ($pass) {'PASS'} else {'INCOMPLETE_OR_FAILED'}
        is_cloud_4vcpu_8gib_certification = $false
        cpu_affinity_logical_cpu_mask = '0xF'
        cpu_affinity_logical_cpu_count = 4
        configured_parallel_workers = 4
        configured_process_helper_cpu_budget = 4
        forward_partition = $Forward
        elapsed_seconds = [Math]::Round($start.Elapsed.TotalSeconds,3)
        peak_working_set_bytes_observed = $peakWorkingSet
        exit_code = $exitCode
        timed_out = $timedOut
        real_gguf_fixture_exists = $true
        unique_pass_marker_found = $logText.Contains($expectedMarker)
        stdout_log = $outLog
        stderr_log = $errLog
        limitations = @(
            'Windows processor affinity is not Linux cgroup CPU quota',
            'Process working set is not a container-wide 8 GiB memory limit',
            'Dirty-tree binary and only a real-model diagnostic partition'
        )
    }
    $record | ConvertTo-Json -Depth 6 | Set-Content "$prefix.json" -Encoding UTF8
    Write-Output ($record | ConvertTo-Json -Compress -Depth 6)
    if (-not $pass) { exit 1 }
} finally {
    if (-not $p.HasExited) { $p.Kill(); $p.WaitForExit() }
    $p.Dispose()
}
