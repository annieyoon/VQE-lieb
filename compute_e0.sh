#!/bin/bash

# E0만 계산하고 저장하는 스크립트
# Usage: ./compute_e0.sh [lattice] [j1] [j2] [reps] [maxiter] [seeds] [procs]
#
# Example:
#   ./compute_e0.sh L=1 1.0 0.3 10 5000 6 6

LATTICE="${1:-L=1}"
J1="${2:-1.0}"
J2="${3:-0.7}"
REPS="${4:-10}"
MAXITER="${5:-10000}"
SEEDS="${6:-6}"
PROCS="${7:-6}"

echo "========================================================================"
echo "Computing E0 (Ground State) Only"
echo "========================================================================"
echo "Lattice:      $LATTICE"
echo "J1:           $J1"
echo "J2:           $J2"
echo "Reps:         $REPS"
echo "Max Iter:     $MAXITER"
echo "Seeds:        $SEEDS"
echo "Processes:    $PROCS"
echo "========================================================================"
echo ""

./run_vqd.sh \
    --lattice="$LATTICE" \
    --j1="$J1" \
    --j2="$J2" \
    --reps="$REPS" \
    --maxiter="$MAXITER" \
    --seeds="$SEEDS" \
    --procs="$PROCS" \
    --save-e0-only

