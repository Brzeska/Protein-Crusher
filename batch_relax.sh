#!/usr/bin/env bash
# Usage: bash batch_relax.sh INPUT_DIR OUTPUT_DIR
#
# Runs relax_pipeline.sh on every .pdb file directly inside INPUT_DIR, one at a
# time, with NSAMPLES protonation samples each. Every run directory goes in
# OUTPUT_DIR. A structure that fails (for example, a broken chain caught at
# capping) is recorded and the batch moves on to the next one.
#
# OUTPUT_DIR also gets:
#   batch.log          everything the pipeline printed, for every structure
#   batch_summary.tsv  one row per structure: outcome, sample counts, run directory
#
# For RMSDs afterwards, each run directory holds raw_input.pdb (an exact copy of
# the input) and, for every sample, sample_NNN/relaxed.pdb (the relaxed structure).
#
# Settings pass through to relax_pipeline.sh as environment variables (see
# bash relax_pipeline.sh --help). Defaults here: NSAMPLES=10, PLATFORM=CUDA.
#
# To keep it running after you close the terminal:
#   nohup bash batch_relax.sh to_relax/ relaxed/ > batch_progress.txt 2>&1 &
# Check on it with:  cat batch_progress.txt
#
# Exit status: 0 every structure passed; 2 some need review, none failed;
# 1 at least one failed.
set -uo pipefail

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }
if [[ ${1:-} == -h || ${1:-} == --help ]]; then usage; exit 0; fi
if [[ $# -ne 2 ]]; then usage >&2; exit 1; fi
if [[ ! -d $1 ]]; then echo "ERROR: no such folder: $1" >&2; exit 1; fi

SCRIPT_DIR=$(cd -- "$(dirname -- "$0")" && pwd)
PIPELINE=$SCRIPT_DIR/relax_pipeline.sh
if [[ ! -f $PIPELINE ]]; then echo "ERROR: relax_pipeline.sh not found beside this script" >&2; exit 1; fi
INPUT_DIR=$(cd -- "$1" && pwd)
mkdir -p -- "$2" || exit 1
OUTPUT_DIR=$(cd -- "$2" && pwd)
export NSAMPLES=${NSAMPLES:-10} PLATFORM=${PLATFORM:-CUDA} RUNS_DIR=$OUTPUT_DIR

shopt -s nullglob
inputs=("$INPUT_DIR"/*.pdb)
shopt -u nullglob
if (( ${#inputs[@]} == 0 )); then echo "ERROR: no .pdb files in $INPUT_DIR" >&2; exit 1; fi

LOG=$OUTPUT_DIR/batch.log
SUMMARY=$OUTPUT_DIR/batch_summary.tsv
if [[ ! -f $SUMMARY ]]; then
    printf 'input\toutcome\texit_code\tsamples\trun_dir\tstarted\tfinished\n' > "$SUMMARY"
fi

now() { date -u +%Y-%m-%dT%H:%M:%SZ; }
say() { printf '%s\n' "$*" | tee -a "$LOG"; }

total=${#inputs[@]}
say "Batch started $(now): $total structures from $INPUT_DIR"
say "Results: $OUTPUT_DIR; settings: NSAMPLES=$NSAMPLES PLATFORM=$PLATFORM"
passed=0 review=0 failed=0 i=0
for input in "${inputs[@]}"; do
    i=$((i + 1))
    name=$(basename -- "$input")
    started=$(now)
    say ""
    say "=== [$i/$total] $name: started $started"
    # The pipeline's output goes to batch.log (live) and to a temporary copy
    # that is read for the run directory and sample counts.
    out=$(mktemp)
    bash "$PIPELINE" "$input" 2>&1 | tee -a "$LOG" > "$out"
    rc=${PIPESTATUS[0]}
    run_dir=$(sed -n 's/^Run directory: //p' "$out" | head -n 1)
    samples=$(sed -n 's/^Samples: \(.*\) (of .*/\1/p' "$out" | tail -n 1)
    rm -f -- "$out"
    case $rc in
        0) outcome=passed;       passed=$((passed + 1)) ;;
        2) outcome=needs_review; review=$((review + 1)) ;;
        *) outcome=failed;       failed=$((failed + 1)) ;;
    esac
    finished=$(now)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$outcome" "$rc" "${samples:--}" \
        "${run_dir:--}" "$started" "$finished" >> "$SUMMARY"
    say "=== [$i/$total] $name: $outcome${samples:+ ($samples)}; finished $finished"
done

say ""
say "Batch finished $(now): $passed passed, $review need review, $failed failed (of $total)."
say "Summary: $SUMMARY"
if (( failed > 0 )); then exit 1; fi
if (( review > 0 )); then exit 2; fi
exit 0
