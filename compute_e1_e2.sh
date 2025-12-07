#!/bin/bash

# E0를 로드하고 E1, E2만 계산하는 스크립트
# Usage: ./compute_e1_e2.sh [lattice] [j1] [j2] [reps] [maxiter] [seeds] [procs]
#
# 자동으로 results/ 폴더에서 최신 e0_state.pkl 파일을 찾습니다
#
# Example:
#   ./compute_e1_e2.sh L=1 1.0 0.3 10 500 2 2

LATTICE="${1:-L=1}"
J1="${2:-1.0}"
J2="${3:-0.3}"
REPS="${4:-10}"
MAXITER="${5:-5000}"
SEEDS="${6:-3}"
PROCS="${7:-3}"

# 자동으로 최신 E0 파일 찾기
echo "🔍 Searching for latest E0 file for $LATTICE..."

# Convert L=1 to L1 for directory pattern
LATTICE_PATTERN=$(echo "$LATTICE" | sed 's/=//')

# Find the most recent e0_state.pkl file for this lattice
E0_PATH=$(find ./kmh_lieb_module/results -name "e0_state.pkl" -path "*ed_vqd_${LATTICE_PATTERN}_*" -type f -printf '%T@ %p\n' 2>/dev/null | sort -rn | head -1 | cut -d' ' -f2-)

if [ -z "$E0_PATH" ]; then
    echo "❌ Error: No E0 file found for $LATTICE"
    echo ""
    echo "Please run compute_e0.sh first:"
    echo "  ./compute_e0.sh $LATTICE $J1 $J2 $REPS 5000 6 6"
    exit 1
fi

echo "✓ Found: $E0_PATH"
echo ""

echo "========================================================================"
echo "Computing E1 and E2 (Using Pre-computed E0)"
echo "========================================================================"
echo "E0 Path:      $E0_PATH"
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
    --load-e0="$E0_PATH"

