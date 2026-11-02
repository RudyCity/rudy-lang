#!/usr/bin/env bash
set -euo pipefail
cd /data/workspace/rudy-lfm3-r8e12-20261102
test -x ./rudy_lfm3_smoke_avx2
echo 'mode,trial,exit,inference_s,rss_mib,health_http,health_s' > avx2_ab.csv
modes=(scalar avx2 avx2 scalar)
for i in 0 1 2 3; do
 mode="${modes[$i]}"
 trial="$((i+1))"
 pre="$(curl -sS --max-time 4 -o /dev/null -w '%{http_code}' http://127.0.0.1:8080/health || echo 000)"
 if [ "$pre" != "200" ]; then echo "HEALTH_GUARD_FAILED $pre" > avx2_ab.status;exit 41;fi
 available="$(awk '/MemAvailable/{print $2}' /proc/meminfo)"
 if [ "$available" -lt 2600000 ]; then echo "RAM_GUARD_FAILED $available" > avx2_ab.status;exit 42;fi
 if [ "$mode" = scalar ]; then export RUDY_LFM3_DISABLE_AVX2=1; else unset RUDY_LFM3_DISABLE_AVX2;fi
 RUDY_LFM3_MATVEC_WORKERS=4 nice -n 12 timeout 150 ./rudy_lfm3_smoke_avx2 ./LFM3-1.7B-Q6_K.gguf 1 > "avx2_${trial}_${mode}.log" 2>&1
 grep -q 'GENERATED count=1 ids=24359' "avx2_${trial}_${mode}.log" || { echo TOKEN_MISMATCH > avx2_ab.status;exit 43;}
 wall="$(awk '/^PERF_INFERENCE_WALL_SECONDS/{print $2}' "avx2_${trial}_${mode}.log")"
 rss="$(awk '/^PEAK_RSS_MiB/{print $2}' "avx2_${trial}_${mode}.log")"
 health="$(curl -sS --max-time 4 -o /dev/null -w '%{http_code},%{time_total}' http://127.0.0.1:8080/health || echo '000,9.9')"
 printf '%s,%s,0,%s,%s,%s\n' "$mode" "$trial" "$wall" "$rss" "$health" >> avx2_ab.csv
 echo "AB_DONE $trial $mode $wall RSS=$rss $health" >> avx2_ab.status
done
for mode in scalar avx2; do
 if [ "$mode" = scalar ]; then export RUDY_LFM3_DISABLE_AVX2=1;else unset RUDY_LFM3_DISABLE_AVX2;fi
 RUDY_LFM3_MATVEC_WORKERS=4 nice -n 12 timeout 150 ./rudy_lfm3_smoke_avx2 ./LFM3-1.7B-Q6_K.gguf 8 > "avx2_8tokens_${mode}.log" 2>&1
 grep -q 'GENERATED count=8 ids=24359' "avx2_8tokens_${mode}.log" || { echo "TOKEN8_FAILED $mode" >> avx2_ab.status;exit 44;}
done
python3 - <<'PY'
import csv,json,statistics,re
rows=list(csv.DictReader(open('avx2_ab.csv',newline='')))
assert len(rows)==4
metrics={}
for mode in ('scalar','avx2'):
 vals=sorted(float(x['inference_s']) for x in rows if x['mode']==mode)
 assert len(vals)==2
 metrics[mode]={'raw_seconds':vals,'median_seconds':statistics.median(vals)}
log={}
for mode in ('scalar','avx2'):
 text=open('avx2_8tokens_'+mode+'.log').read()
 generated=next(s for s in text.splitlines() if s.startswith('GENERATED count='))
 log[mode]=generated
m1=re.search(r'ids=([^ ]+) logits=',log['scalar'])
m2=re.search(r'ids=([^ ]+) logits=',log['avx2'])
if m1.group(1)!=m2.group(1):raise RuntimeError('AVX2 8-token ID divergence')
data={'n_per_mode':2,'measurements':rows,'median':metrics,
      'eight_token_ids_equal':True,'eight_token_logs':log,
      'caution':'2 runs/mode; not p95 or statistical speed certification; shared machine.'}
open('avx2_ab_stats.json','w').write(json.dumps(data,indent=2)+'\n')
print('AVX2_AB_PASS',json.dumps(metrics),flush=True)
PY
echo AVX2_AB_COMPLETE >> avx2_ab.status
