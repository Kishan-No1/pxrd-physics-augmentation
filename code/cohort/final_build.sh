#!/usr/bin/env bash
# The final cohort build for Amendment A (items a, b and g), one command, run from JAC/ on Nov 19
# (D-33). Works whether Sergio sent all, some or none of the 13 missing original-20 formulas:
# - put any formula that arrived into cohort/original20.csv first (replace "unknown");
# - samples still "unknown" get the §6.5 fallback (§12, 2026-11-15), and the patterns removed only
#   by that fallback are written as the exploratory set (§12, 2026-11-19) in real_data_external/exploratory/.
#
#   bash cohort/final_build.sh          # check only: shows what will run, changes nothing
#   bash cohort/final_build.sh --run    # do it (about 3 min on this Mac)
#
# Steps: cohort tests; move the provisional build aside (kept, never deleted); final build;
# twin levels (cohort and exploratory set); label audit on the new 30-pattern sample; power
# simulation at the final n. Everything stays local (real_data_external/ never goes on a pod).
# IN, AMD, FOLDS and O20 can be overridden for a rehearsal.
set -euo pipefail
cd "$(dirname "$0")/.."
CPY=cohort/.venv/bin/python
TPY=.venv/bin/python
IN="${IN:-real_data_external}"
AMD="${AMD:-docs/journal_extension/amendmentA}"
FOLDS="${FOLDS:-training/output/rerooted/folds_papersplit.parquet}"
O20="${O20:-cohort/original20.csv}"
FB=cohort/original20_fallback.csv
OUT="$IN/cohort"
EXP="$IN/exploratory"
RUN=0; [ "${1:-}" = "--run" ] && RUN=1

say () { printf '\n== %s\n' "$*"; }

say "original-20 formulas"
UNKNOWN=$("$CPY" - "$O20" <<'PY'
import sys; sys.path.insert(0, "cohort")
import build_cohort as bc
keys, unknown = bc.load_original20(__import__("pathlib").Path(sys.argv[1]))
print(f"known {len(keys)}, unknown {len(unknown)}: {' '.join(unknown) or '-'}", file=sys.stderr)
print(len(unknown))
PY
)
if [ "$UNKNOWN" -gt 0 ]; then
  FLAGS=(--independence-fallback "$FB" --exploratory-out "$EXP")
  echo "-> $UNKNOWN sample(s) fall back (§12, 2026-11-15); their removals become the exploratory set"
  echo "   If the exploratory set is not empty, add the §12 exploratory-set row before scoring:"
  echo "   $AMD/S12_exploratory_set_DRAFT.md (with Sergio's 10 formulas, the rehearsal gave an empty set, D-38)"
else
  FLAGS=()
  echo "-> every formula known: registered §6.5 rule only, no fallback, no exploratory set"
fi

say "existing build in $OUT"
STATE=$("$CPY" - "$OUT/flow.json" <<'PY'
import json, sys
from pathlib import Path
p = Path(sys.argv[1])
if not p.exists():
    print("none")
else:
    d = json.loads(p.read_text())
    print(("provisional" if d.get("provisional") else "final") + " " + d["written"][:10])
PY
)
echo "$STATE"
case "$STATE" in
  final*) echo "A final build already exists. Stop: never rebuild after Amendment A (move it aside by hand only if Amendment A is not yet registered)."; exit 1 ;;
esac
[ -e "$EXP" ] && { echo "$EXP already exists: move it aside first"; exit 1; }
ARCHIVE="$IN/_provisional_${STATE#provisional }"

say "plan"
echo "1. $CPY -m pytest -q cohort/tests"
[ "$STATE" != none ] && echo "2. mv $OUT $ARCHIVE   (kept; local only)"
echo "3. $CPY cohort/build_cohort.py build --in-dir $IN --folds $FOLDS --original20 $O20 ${FLAGS[*]:-} --final"
echo "4. $CPY cohort/twin_levels.py --build $OUT$( [ "$UNKNOWN" -gt 0 ] && echo "   and --build $EXP")"
echo "5. $CPY cohort/audit_labels.py --build $OUT --in-dir $IN"
echo "6. $TPY training/power_sim.py --n <n(P)> --n-none <none in P> --out $AMD/power_sim_n<n>_none<none>.json"
[ "$RUN" = 1 ] || { echo; echo "check only; nothing changed. Run with --run."; exit 0; }

say "1. tests"
"$CPY" -m pytest -q cohort/tests | tail -1
if [ "$STATE" != none ]; then
  say "2. provisional build -> $ARCHIVE"
  [ -e "$ARCHIVE" ] && { echo "$ARCHIVE exists; stop"; exit 1; }
  mv "$OUT" "$ARCHIVE"
fi
say "3. final build"
"$CPY" cohort/build_cohort.py build --in-dir "$IN" --folds "$FOLDS" --original20 "$O20" ${FLAGS[@]+"${FLAGS[@]}"} --final
say "4. twin levels"
"$CPY" cohort/twin_levels.py --build "$OUT"
[ "$UNKNOWN" -gt 0 ] && "$CPY" cohort/twin_levels.py --build "$EXP"
say "5. label audit"
"$CPY" cohort/audit_labels.py --build "$OUT" --in-dir "$IN"
say "6. power"
read -r NP NNONE < <("$CPY" - "$OUT/labels/twin_levels.csv" <<'PY'
import csv, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["in_P"] == "True"]
print(len(rows), sum(r["twin_level"] == "none" for r in rows))
PY
)
mkdir -p "$AMD"
"$TPY" training/power_sim.py --n "$NP" --n-none "$NNONE" --out "$AMD/power_sim_n${NP}_none${NNONE}.json"

say "done: n(P) $NP, none in P $NNONE"
NEXP=0; [ -f "$EXP/flow.json" ] && NEXP=$("$CPY" -c "import json,sys; print(json.load(open(sys.argv[1]))['n'])" "$EXP/flow.json")
echo "exploratory set: $NEXP pattern(s)"
echo "Next (cod): update the §12 2026-11-15 row's numbers (fallback used for $UNKNOWN sample(s)) in the .md and Doc tab t.0."
if [ "$NEXP" -gt 0 ]; then
  echo "The exploratory set is not empty: add the §12 row in $AMD/S12_exploratory_set_DRAFT.md before scoring."
else
  echo "The exploratory set is empty: no exploratory row; Stage 3 does not score it (score_cohort.py cannot read an empty manifest)."
fi
echo "Then Amendment A: docs/journal_extension/amendmentA/prepare_amendmentA.py."
