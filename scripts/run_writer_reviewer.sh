#!/usr/bin/env bash
# Writer experiment (experiment_plans/writer_reviewer.md), end to end:
#   1. offline tests (scripts/test_writer_reviewer.py)
#   2. scripts/smoke_tools.py
#   3. base run of MATH_ollama_minimal.yaml, stopped after results interpretation (~37 min)
#   4. six forks of it: writer qwen3.8:27b r1-r3, then gemma4:31b r1-r3 (~2.5-2.9 h); stops at the first failure
#   5. cross-scoring with scripts/score_papers.py (~37 min)
#   6. per-fork summaries, the final results table, and whether every fork left its source run unchanged
# Total ~3.4-3.8 h. Run it in tmux (tmux new -s wr) and run no other GPU job meanwhile.
# Everything printed is also written to results/runs/run_writer_reviewer_<timestamp>.log.
#
# Usage (from anywhere): scripts/run_writer_reviewer.sh
set -euo pipefail

cd "$(dirname "$(readlink -f "$0")")/.."

if [[ "${CONDA_DEFAULT_ENV:-}" != "torch-rocm" ]]; then
  # conda's activate scripts read unset variables
  set +u
  source "$(conda info --base)/etc/profile.d/conda.sh"
  conda activate torch-rocm
  set -u
fi

TS=$(date +%Y%m%d-%H%M%S)
mkdir -p results/runs results/eval
LOG="results/runs/run_writer_reviewer_${TS}.log"
exec > >(tee -a "$LOG") 2>&1

STEP="setup"
step() {
  STEP="$1"
  echo
  echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] ${STEP} ==="
}
on_error() {
  echo
  echo "FAILED at step '${STEP}' ($(date '+%Y-%m-%d %H:%M:%S')); log: ${LOG}"
}
trap on_error ERR

echo "Writer experiment, log ${LOG} (git $(git rev-parse --short HEAD), conda env ${CONDA_DEFAULT_ENV})"

step "1/6 offline tests"
python scripts/test_writer_reviewer.py

step "2/6 smoke test"
python scripts/smoke_tools.py

step "3/6 base run, stops after results interpretation"
python ai_lab_repo.py --yaml-location experiment_configs/MATH_ollama_minimal.yaml --stop-after "results interpretation"
BASE=$(ls -d results/runs/*_MATH_ollama_minimal | tail -1)/paper0_lab1
if [[ ! -f "$BASE/state.pkl" ]] || ! grep -q "Stopped after 'results interpretation'" "$(dirname "$BASE")/run.log"; then
  echo "FAILED at step '${STEP}': $BASE did not stop cleanly after results interpretation"
  exit 1
fi
echo "Base lab: $BASE"
python scripts/summarize_run.py --run-dir "$(dirname "$BASE")"

FORKS=()
for w in qwen gemma; do
  for r in 1 2 3; do
    step "4/6 fork: writer ${w}, repeat r${r}"
    python ai_lab_repo.py --yaml-location "experiment_configs/wr_${w}.yaml" --fork-from "$BASE" --variant "r${r}"
    FORK=$(ls -d results/runs/*_wr_${w}_r${r} | tail -1)
    echo "Fork run: $FORK"
    FORKS+=("$FORK")
  done
done

step "5/6 cross-scoring"
OUT="results/eval/writer_reviewer_${TS}"
python scripts/score_papers.py "${FORKS[@]}" --out-prefix "$OUT"

step "6/6 per-fork summaries"
for d in "${FORKS[@]}"; do
  python scripts/summarize_run.py --run-dir "$d"
done

step "final results table (${OUT}.md)"
cat "${OUT}.md"

step "source runs unchanged (fork.json)"
if python - "${FORKS[@]}" <<'EOF'
import json, os, sys
ok = True
for run in sys.argv[1:]:
    path = os.path.join(run, "paper0_lab1", "fork.json")
    try:
        with open(path) as f: value = json.load(f).get("source_unchanged")
    except (OSError, ValueError) as e: value = f"unreadable ({e})"
    print(f"{run}: source_unchanged = {value}")
    ok = ok and value is True
print(f"ALL SOURCE RUNS UNCHANGED: {'yes' if ok else 'no'}")
sys.exit(0 if ok else 1)
EOF
then
  echo
  echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] done; table ${OUT}.md, log ${LOG} ==="
else
  echo "WARNING: a fork did not confirm that its source run is unchanged (see above)"
  exit 1
fi
