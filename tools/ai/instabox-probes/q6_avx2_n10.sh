#!/usr/bin/env bash
set -euo pipefail
cd /data/workspace/rudy-lfm3-r8e12-20261102
test -f avx2_ab_stats.json
echo 'trial,inference_seconds,peak_rss_mib,health_seconds,mem_available_kib' > avx2_n10.csv
for trial in $(seq 1 10); do
 available="$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
 test "$available" -gt 2600000 || { echo "RAM_GUARD_FAIL $trial";exit 3;}
 http="$(curl -s -m 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health)"
 test "$http" = 200 || { echo "SERVICE_GUARD_FAIL $trial $http";exit 4;}
 RUDY_LFM3_MATVEC_WORKERS=4 nice -n 12 timeout 110 ./rudy_lfm3_smoke_avx2 ./LFM3-1.7B-Q6_K.gguf 1 > "avx2_n10_${trial}.log" 2>&1
 grep -q 'GENERATED count=1 ids=24359' "avx2_n10_${trial}.log" || { echo "TOKEN_PARITY_FAIL $trial";exit 5;}
 sec="$(awk '/^PERF_INFERENCE_WALL_SECONDS/{print $2}' "avx2_n10_${trial}.log")"
 rss="$(awk '/^PEAK_RSS_MiB/{print $2}' "avx2_n10_${trial}.log")"
 h="$(curl -sS --max-time 4 -o /dev/null -w '%{http_code},%{time_total}' http://127.0.0.1:8080/health)"
 case "$h" in 200,*) ;; *) echo "SERVICE_POST_RUN_FAIL $trial";exit 6;; esac
 printf '%s,%s,%s,%s,%s\n' "$trial" "$sec" "$rss" "${h#200,}" "$available" >> avx2_n10.csv
 echo "AVX2_N10_DONE $trial infer=$sec rss=$rss health=$h" >> avx2_n10.status
done
python3 - <<'PY'
import csv,json,math,statistics
rows=list(csv.DictReader(open('avx2_n10.csv',newline='')))
assert len(rows)==10
s=sorted(float(r['inference_seconds']) for r in rows)
q50=statistics.median(s)
index=(len(s)-1)*0.95
lower=math.floor(index)
q95=s[lower]+(index-lower)*(s[min(lower+1,len(s)-1)]-s[lower])
result={"n":10,"p50_seconds":q50,"p95_seconds_linear":q95,
        "min_seconds":float(s[0]),"max_seconds":float(s[-1]),
        "samples":rows,"note":"10 sequential warm-cache process runs on active Instabox; not controlled cold-start or production p95"}
open('avx2_n10_stats.json','w').write(json.dumps(result,indent=2)+'\n')
print('N10_PASS p50',q50,'p95',q95,flush=True)
PY
echo AVX2_N10_PASS >> avx2_n10.status
