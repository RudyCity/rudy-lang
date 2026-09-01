# ==============================================================================
# Rudy vs Node.js Comparative Benchmark Runner
# ==============================================================================

Write-Host "==================================================================" -ForegroundColor Cyan
Write-Host "     RUDY (C11 NATIVE) VS NODE.JS (V8) LIVE BENCHMARK MATRIX      " -ForegroundColor Cyan
Write-Host "==================================================================" -ForegroundColor Cyan

# 1. Cold Startup Measurement (10-run average)
Write-Host "`n[1] Measuring Cold Startup Time (10 runs average)..." -ForegroundColor Yellow

$rudy_starts = @()
for ($i = 0; $i -lt 10; $i++) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & .\build\Release\rudy.exe -c "x = 1 + 1" | Out-Null
    $sw.Stop()
    $rudy_starts += $sw.Elapsed.TotalMilliseconds
}
$rudy_avg_start = ($rudy_starts | Measure-Object -Average).Average

$node_starts = @()
for ($i = 0; $i -lt 10; $i++) {
    $sw = [System.Diagnostics.Stopwatch]::StartNew()
    & node -e "let x = 1 + 1" | Out-Null
    $sw.Stop()
    $node_starts += $sw.Elapsed.TotalMilliseconds
}
$node_avg_start = ($node_starts | Measure-Object -Average).Average

Write-Host "  - Rudy Cold Startup    : $([Math]::Round($rudy_avg_start, 2)) ms" -ForegroundColor Green
Write-Host "  - Node.js Cold Startup : $([Math]::Round($node_avg_start, 2)) ms" -ForegroundColor Red
$start_ratio = [Math]::Round($node_avg_start / $rudy_avg_start, 1)
Write-Host "  -> Rudy is $start_ratio x FASTER at Cold Startup!" -ForegroundColor Cyan

# 2. Running Rudy Benchmark Suite
Write-Host "`n[2] Executing Rudy Deep Benchmark Suite..." -ForegroundColor Yellow
$rudy_raw = & .\build\Release\rudy.exe benchmarks\rudy_bench.rdy

# Parse Rudy Output
$rudy_fib = [double](($rudy_raw | Select-String "BENCH_FIB:(.*?):").Matches.Groups[1].Value)
$rudy_json = [double](($rudy_raw | Select-String "BENCH_JSON:(.*)").Matches.Groups[1].Value)
$rudy_sort = [double](($rudy_raw | Select-String "BENCH_SORT:(.*?):").Matches.Groups[1].Value)
$rudy_regex = [double](($rudy_raw | Select-String "BENCH_REGEX:(.*)").Matches.Groups[1].Value)
$rudy_io = [double](($rudy_raw | Select-String "BENCH_IO:(.*?):").Matches.Groups[1].Value)
$rudy_mem = [double](($rudy_raw | Select-String "BENCH_MEM:(.*?):").Matches.Groups[1].Value)

# 3. Running Node.js Benchmark Suite
Write-Host "`n[3] Executing Node.js Deep Benchmark Suite..." -ForegroundColor Yellow
$node_raw = & node benchmarks\node_bench.js

# Parse Node Output
$node_fib = [double](($node_raw | Select-String "BENCH_FIB:(.*?):").Matches.Groups[1].Value)
$node_json = [double](($node_raw | Select-String "BENCH_JSON:(.*)").Matches.Groups[1].Value)
$node_sort = [double](($node_raw | Select-String "BENCH_SORT:(.*?):").Matches.Groups[1].Value)
$node_regex = [double](($node_raw | Select-String "BENCH_REGEX:(.*)").Matches.Groups[1].Value)
$node_io = [double](($node_raw | Select-String "BENCH_IO:(.*?):").Matches.Groups[1].Value)
$node_mem = [double](($node_raw | Select-String "BENCH_MEM:(.*?):").Matches.Groups[1].Value)

# Clean temporary files
if (Test-Path "bench_tmp.txt") { Remove-Item "bench_tmp.txt" -Force }
if (Test-Path "bench_tmp_node.txt") { Remove-Item "bench_tmp_node.txt" -Force }

# 4. Printing Beautiful Side-by-Side Comparison Table
Write-Host "`n==========================================================================================" -ForegroundColor Cyan
Write-Host "                EMPIRICAL BENCHMARK MATRIX: RUDY VS NODE.JS (V24.13.0)                    " -ForegroundColor Cyan
Write-Host "==========================================================================================" -ForegroundColor Cyan
Write-Host ("{0,-32} | {1,-14} | {2,-14} | {3,-18}" -f "Benchmark Category", "Rudy (v7.51.0)", "Node.js (v24)", "Performance Ratio")
Write-Host "------------------------------------------------------------------------------------------"

function Format-Row($name, $rudy_val, $node_val, $unit, $lowerIsBetter = $true) {
    $r_str = "$([Math]::Round($rudy_val, 4)) $unit"
    $n_str = "$([Math]::Round($node_val, 4)) $unit"
    
    if ($lowerIsBetter) {
        if ($rudy_val -le $node_val) {
            $ratio = [Math]::Round($node_val / [Math]::Max(0.0001, $rudy_val), 1)
            $verdict = "⚡ Rudy $ratio x faster"
        } else {
            $ratio = [Math]::Round($rudy_val / [Math]::Max(0.0001, $node_val), 1)
            $verdict = "Node.js $ratio x faster"
        }
    } else {
        if ($rudy_val -ge $node_val) {
            $ratio = [Math]::Round($rudy_val / [Math]::Max(0.0001, $node_val), 1)
            $verdict = "⚡ Rudy $ratio x better"
        } else {
            $ratio = [Math]::Round($node_val / [Math]::Max(0.0001, $rudy_val), 1)
            $verdict = "Node.js $ratio x better"
        }
    }
    
    Write-Host ("{0,-32} | {1,-14} | {2,-14} | {3,-18}" -f $name, $r_str, $n_str, $verdict)
}

Format-Row "1. Cold Startup Time" $rudy_avg_start $node_avg_start "ms"
Format-Row "2. Memory Footprint (RAM)" $rudy_mem $node_mem "MB"
Format-Row "3. Recursive Math (fib 32)" $rudy_fib $node_fib "s"
Format-Row "4. JSON 100k Serialize/Parse" $rudy_json $node_json "s"
Format-Row "5. QuickSort 50k Elements" $rudy_sort $node_sort "s"
Format-Row "6. Regex 100k Search/Sub" $rudy_regex $node_regex "s"
Format-Row "7. File I/O 20k Records" $rudy_io $node_io "s"

Write-Host "==========================================================================================" -ForegroundColor Cyan
