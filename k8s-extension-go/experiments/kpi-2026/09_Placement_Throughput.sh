#!/usr/bin/env bash
# KPI 9 self-check tool: precheck | run N REPS OUTDIR | summary OUTDIR
cd "$(dirname "$0")" || exit 1
case "$1" in
  precheck) exec python3 kpi9_check.py precheck ;;
  run)      exec python3 -u run_kpi9.py "${2:-200}" "${3:-3}" "${4:-results/kpi9}" ;;
  summary)  exec python3 kpi9_check.py summary "${2:-results/kpi9}" ;;
  *) echo "usage: $0 {precheck|run N REPS OUTDIR|summary OUTDIR}"; exit 2 ;;
esac
