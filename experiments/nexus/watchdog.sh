#!/bin/bash
# Login-node watchdog (light: file moves only). Every 2 minutes: requeue failed tasks (at most 3 attempts each;
# attempts are counted in queue/attempts/<task>), and append queue counts to logs/watchdog.log.
#   nohup bash watchdog.sh >/dev/null 2>&1 &
B=${MEM27_BASE:?set MEM27_BASE (see site.env.example)}
Q=$B/queue
mkdir -p $Q/attempts
while true; do
  for f in $Q/failed/*.task; do
    [ -f "$f" ] || continue
    t=$(basename "$f"); n=$(cat "$Q/attempts/$t" 2>/dev/null || echo 0)
    if (( n < 3 )); then echo $((n + 1)) > "$Q/attempts/$t"; mv "$f" "$Q/pending/$t"; fi
  done
  python3 $B/nexus/patch_readtime_tasks.py $Q/pending/55_readtime_*.task > /dev/null 2>&1
  echo "$(date '+%F %T') pending $(ls $Q/pending | wc -l) running $(ls $Q/running | grep -vc '^\.pid') done $(ls $Q/done | grep -c '\.task$') failed $(ls $Q/failed | wc -l) workers $(squeue -u $USER -h -t R | grep -c m27v_)" >> $B/logs/watchdog.log
  i=$(( ${i:-0} + 1 ))
  if (( i % 5 == 1 )); then  # every ~10 min: merge memory-system shards, rebuild results/SUMMARY.md
    ( cd $B/repo && source $B/nexus/env_nexus.sh >/dev/null 2>&1 && \
      nice $PY_MAIN $B/nexus/merge_memsys.py --runs $B/runs --histories $B/data/lme_m_20_h/histories.txt > $B/results/memsys_merge.json 2>&1; \
      nice $PY_MAIN $B/nexus/collect.py --runs $B/runs --data $B/data --out $B/results > /dev/null 2>> $B/logs/collect.err; \
      nice $PY_MAIN $B/nexus/manifest.py --B $B > /dev/null 2>> $B/logs/collect.err )
  fi
  sleep 120
done
