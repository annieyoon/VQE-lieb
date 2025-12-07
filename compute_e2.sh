#!/bin/bash

# E0, E1을 로드하고 E2만 계산하는 스크립트
# Usage: ./compute_e2.sh [lattice] [j1] [j2] [reps] [maxiter] [seeds] [procs]
#
# 자동으로 results/ 폴더에서 최신 e0_state.pkl, e1_state.pkl 파일을 찾습니다
#
# Example:
#   ./compute_e2.sh L=1 1.0 0.3 10 500 2 2

LATTICE="${1:-L=1}"
J1="${2:-1.0}"
J2="${3:-0.3}"
REPS="${4:-10}"
MAXITER="${5:-10000}"
SEEDS="${6:-3}"
PROCS="${7:-3}"

# 자동으로 최신 E0, E1 파일 찾기
echo "🔍 Searching for latest E0 and E1 files for $LATTICE..."

# Convert L=1 to L1 for directory pattern
LATTICE_PATTERN=$(echo "$LATTICE" | sed 's/=//')

E0_PATH="/home/annie/VQE-lieb/kmh_lieb_module/results/ed_vqd_L1_J2=0.3_s=0/e0_state.pkl"
E1_PATH="/home/annie/VQE-lieb/kmh_lieb_module/results/ed_vqd_L1_J2=0.3_s=0/e1_state.pkl"

if [ -z "$E0_PATH" ]; then
    echo "❌ Error: No E0 file found for $LATTICE"
    echo ""
    echo "Please run compute_e0.sh first:"
    echo "  ./compute_e0.sh $LATTICE $J1 $J2 $REPS 5000 6 6"
    exit 1
fi

if [ -z "$E1_PATH" ]; then
    echo "❌ Error: No E1 file found for $LATTICE"
    echo ""
    echo "Please run compute_e1_e2.sh first to compute E1:"
    echo "  ./compute_e1_e2.sh $LATTICE $J1 $J2 $REPS 5000 3 3"
    exit 1
fi

echo "✓ Found E0: $E0_PATH"
echo "✓ Found E1: $E1_PATH"
echo ""

echo "========================================================================"
echo "Computing E2 Only (Using Pre-computed E0 and E1)"
echo "========================================================================"
echo "E0 Path:      $E0_PATH"
echo "E1 Path:      $E1_PATH"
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
    --load-e0="$E0_PATH" \
    --load-e1="$E1_PATH"


