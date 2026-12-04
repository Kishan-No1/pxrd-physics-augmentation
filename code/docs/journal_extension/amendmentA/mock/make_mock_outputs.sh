#!/usr/bin/env bash
# Amendment A item (d): run_analysis.py outputs on a simulated mock cohort with planted effects.
# Simulated data only (sim_build: the Nov 12 dry-run cohort; sim_original20: 20 of its files renamed).
# Run from JAC/. Writes docs/journal_extension/amendmentA/mock/outputs/<scenario>/ once.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
M=docs/journal_extension/amendmentA/mock
PY=.venv/bin/python
OUT=$M/outputs
[ -e "$OUT" ] && { echo "$OUT exists; outputs are written once"; exit 1; }
mkdir -p "$OUT"
run () {   # $1 name $2 delta $3.. extra fake_preds flags
  local n=$1 d=$2; shift 2
  "$PY" $M/fake_preds.py $M/sim_build "$OUT/$n/pred" "$d" --o20-labels $M/sim_original20_labels.csv \
      --models training/prereg_models.csv "$@"
  "$PY" training/run_analysis.py --pred "$OUT/$n/pred" --pred-zero "$OUT/$n/pred" --pred-8bit "$OUT/$n/pred" \
      --build $M/sim_build --original20-labels $M/sim_original20_labels.csv --out "$OUT/$n/analysis" | tail -2
  echo "== $n (planted $d pp)"; sed -n 3,9p "$OUT/$n/analysis/results.md"
}
run null 0
run plus5 5
run minus5 -5
run plus30 30
run contingency_seeds012_no1d 5 --seeds 0,1,2 --no-1d
( cd "$OUT" && find . -type f ! -name SHA256SUMS | sort | sed 's#^\./##' | while read -r f; do shasum -a 256 "$f"; done > SHA256SUMS )
echo "wrote $OUT ($(wc -l < "$OUT/SHA256SUMS") files)"
