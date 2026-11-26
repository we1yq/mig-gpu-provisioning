#!/usr/bin/env bash
# KPI 3 self-check tool: precheck | run REPS OUTDIR | solo OUTDIR | summary OUTDIR
cd "$(dirname "$0")" || exit 1
case "$1" in
  precheck) exec python3 kpi3_check.py precheck ;;
  run)      exec python3 -u run_kpi3.py "${2:-3}" "${3:-results/kpi3}" 3,4,5 ;;
  solo)     exec python3 kpi3_check.py solo "${2:-results/kpi3}" ;;
  summary)  exec python3 kpi3_check.py summary "${2:-results/kpi3}" ;;
  *) echo "usage: $0 {precheck|run REPS OUTDIR|solo OUTDIR|summary OUTDIR}"; exit 2 ;;
esac
