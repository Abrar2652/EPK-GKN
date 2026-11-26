#!/usr/bin/env bash
# Regenerate every table and data figure from the records (and compile the manuscript if its source is present).
#   analysis/scripts/build_paper.sh [output_dir]     (default: analysis/build)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
OUT="${1:-$ROOT/analysis/build}"
mkdir -p "$OUT"
OUT="$(cd "$OUT" && pwd)"
# Tables and figures go next to the manuscript source when it is present (analysis/paper/main.tex),
# otherwise into the output directory.
if [ -f "$ROOT/analysis/paper/main.tex" ]; then TABLES="$ROOT/analysis/paper/tables"; FIGURES="$ROOT/analysis/paper/figures"
else TABLES="$OUT/tables"; FIGURES="$OUT/figures"; SKIP_LATEX=1; fi
mkdir -p "$TABLES" "$FIGURES"
"$PY" "$ROOT/analysis/scripts/audit_records.py" --out "$OUT/campaign"
"$PY" "$ROOT/analysis/scripts/make_followup_tables.py" --records "$ROOT/analysis/records/followup" --campaign "$OUT/campaign/headline_pairs.json" --out "$OUT/followup"
"$PY" "$ROOT/analysis/scripts/make_audit_tables.py" --records "$ROOT/analysis/records" --out "$OUT/audit"
"$PY" "$ROOT/analysis/scripts/make_theory_tables.py" --out "$OUT/theory"
( cd "$ROOT/analysis/scripts" && "$PY" make_tu_tie_tables.py --records "$ROOT/analysis/records" --campaign "$OUT/campaign/stats.json" --out "$OUT/tu_tie" )
cp "$OUT"/tu_tie/tables/*.tex "$TABLES/"
( cd "$ROOT/analysis/scripts" && "$PY" analyze_convergence.py --campaign "$OUT/campaign/stats.json" --out "$OUT/convergence" \
  && "$PY" make_position_tables.py --records "$ROOT/analysis/records" --out "$OUT/position" \
  && "$PY" make_latency_tables.py --records "$ROOT/analysis/records" --out "$OUT/latency" \
  && "$PY" analyze_addmean_tie.py --out "$OUT/addmean_tie" >/dev/null )
cp "$OUT"/convergence/tables/*.tex "$OUT"/position/tables/*.tex "$OUT"/latency/tables/*.tex "$OUT"/addmean_tie/tables/*.tex "$TABLES/"
cp "$OUT"/campaign/tables/*.tex "$OUT"/followup/tables/*.tex "$OUT"/audit/tables/*.tex "$OUT"/theory/tables/*.tex "$TABLES/"
# Data figures (one script per figure; shared style in figs/figstyle.py).
for f in overview tu_forest placement_ladder collisions ten_vertex cost relabel convergence latency; do
  ( cd "$ROOT/analysis/scripts/figs" && "$PY" "fig_$f.py" --build "$OUT" --out "$FIGURES" )
done
if [ "${SKIP_LATEX:-0}" != "1" ]; then
  cd "$ROOT/analysis/paper"
  latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex >/dev/null
  echo "PDF: $ROOT/analysis/paper/main.pdf"
fi
