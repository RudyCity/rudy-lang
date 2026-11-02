#!/usr/bin/env bash
set -euo pipefail
cd /data/workspace/rudy-lfm3-r8e12-20261102
test -x ./rudy_lfm3_smoke
test -f ./LFM3-1.7B-Q6_K.gguf
MODEL_HASH="54e1bd947c77167823d45bf495f1c3e2d226ca7fb242f83cfa141ee3a6ab55c6"
printf '%s  %s\n' "$MODEL_HASH" "LFM3-1.7B-Q6_K.gguf" | sha256sum -c -
printf 'RUN_BEGIN host=%s time=%s\n' "$(hostname)" "$(date -u +%FT%TZ)" > opt_summary.txt
printf 'CPU_COUNT=%s\n' "$(nproc)" >> opt_summary.txt
printf 'CGROUP_CPU_MAX=%s\n' "$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo unknown)" >> opt_summary.txt
printf 'CGROUP_MEMORY_MAX=%s\n' "$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo unknown)" >> opt_summary.txt
printf 'AVX2=%s\n' "$(grep -m1 -o avx2 /proc/cpuinfo || echo absent)" >> opt_summary.txt
echo 'workers,trial,exit,model_load_wall_s,inference_wall_s,total_wall_s,peak_rss_mib,health_http,health_total_seconds,available_kib' > opt_runs.csv
for workers in 2 4; do
 for trial in 1 2 3; do
  available="$(awk '/MemAvailable:/{print $2}' /proc/meminfo)"
  health="$(curl -sS --max-time 5 -o /dev/null -w '%{http_code},%{time_total}' http://127.0.0.1:8080/health || echo '000,9.999')"
  case "$health" in 200,*) ;; *) echo "HEALTH_GUARD_FAILED $health" >> opt_summary.txt;exit 23;; esac
  if [ "$available" -lt 2700000 ]; then echo "RAM_GUARD_FAILED $available" >> opt_summary.txt;exit 24;fi
  id="w${workers}_r${trial}"
  RUDY_LFM3_MATVEC_WORKERS="$workers" nice -n 12 timeout 150 ./rudy_lfm3_smoke ./LFM3-1.7B-Q6_K.gguf 1 > "opt_${id}.log" 2>&1
  ret="$?"
  if [ "$ret" -ne 0 ]; then echo "NATIVE_FAIL $id $ret" >> opt_summary.txt;exit "$ret";fi
  grep -q 'GENERATED count=1 ids=24359' "opt_${id}.log" || { echo "TOKEN_MISMATCH $id" >> opt_summary.txt;exit 26;}
  load="$(sed -n 's/.*elapsed_s=\([0-9.]*\).*/\1/p' "opt_${id}.log" | head -1)"
  infer="$(awk '/^PERF_INFERENCE_WALL_SECONDS/{print $2}' "opt_${id}.log")"
  total="$(awk '/^PERF_ELAPSED_TOTAL_SECONDS/{print $2}' "opt_${id}.log")"
  rss="$(awk '/^PEAK_RSS_MiB/{print $2}' "opt_${id}.log")"
  posthealth="$(curl -sS --max-time 5 -o /dev/null -w '%{http_code},%{time_total}' http://127.0.0.1:8080/health || echo '000,9.999')"
  printf '%s,%s,%s,%s,%s,%s,%s,%s,%s\n' "$workers" "$trial" "$ret" "$load" "$infer" "$total" "$rss" "$posthealth" "$available" >> opt_runs.csv
  echo "SAMPLE_DONE $id infer_s=$infer rss_mib=$rss health=$posthealth" >> opt_summary.txt
 done
done
python3 - <<'PY'
import csv,statistics,math,json
with open("opt_runs.csv",newline="") as f:rows=list(csv.DictReader(f))
result={"records":rows,"per_worker":{},"n_per_worker":3}
for w in ("2","4"):
 seq=[float(row["inference_wall_s"]) for row in rows if row["workers"]==w]
 if len(seq)!=3:raise RuntimeError("Missing samples")
 seq.sort()
 result["per_worker"][w]={"n":len(seq),"p50_seconds":statistics.median(seq),
        "p95_seconds_linear_interpolated":seq[1]+0.9*(seq[2]-seq[1]),
        "min_seconds":seq[0],"max_seconds":seq[-1]}
print("EXPLORATORY_SUMMARY",json.dumps(result["per_worker"],sort_keys=True),flush=True)
open("opt_stats.json","w").write(json.dumps(result,indent=2)+"\n")
PY
echo SERIAL_BENCH_PASS >> opt_summary.txt
