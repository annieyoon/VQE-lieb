#!/bin/bash

# VQD 실행 스크립트
# Usage: ./run_vqd.sh [options]
#
# Options:
#   --lattice=L     Lattice size (L=1, L=2, L=4) [default: L=1]
#   --j1=VALUE      J1 coupling [default: 1.0]
#   --j2=VALUE      J2 coupling [default: 0.3]
#   --reps=N        Number of repetitions [default: 10]
#   --maxiter=N     Maximum iterations [default: 5000]
#   --seeds=N       Number of seeds [default: 6]
#   --procs=N       Number of processes [default: 6]
#   --load-e0=PATH  Load E0 from file
#   --save-e0-only  Only compute and save E0
#   --help          Show this help message

set -e  # Exit on error

# Default values
LATTICE="L=1"
J1="1.0"
J2="0.3"
REPS="10"
MAXITER="5000"
SEEDS="6"
PROCS="6"
LOAD_E0=""
SAVE_E0_ONLY=""

# Parse arguments
for arg in "$@"; do
    case $arg in
        --lattice=*)
            LATTICE="${arg#*=}"
            ;;
        --j1=*)
            J1="${arg#*=}"
            ;;
        --j2=*)
            J2="${arg#*=}"
            ;;
        --reps=*)
            REPS="${arg#*=}"
            ;;
        --maxiter=*)
            MAXITER="${arg#*=}"
            ;;
        --seeds=*)
            SEEDS="${arg#*=}"
            ;;
        --procs=*)
            PROCS="${arg#*=}"
            ;;
        --load-e0=*)
            LOAD_E0="${arg#*=}"
            ;;
        --save-e0-only)
            SAVE_E0_ONLY="--save-e0-only"
            ;;
        --help)
            echo "VQD 실행 스크립트"
            echo ""
            echo "Usage: ./run_vqd.sh [options]"
            echo ""
            echo "Options:"
            echo "  --lattice=L     Lattice size (L=1, L=2, L=4) [default: L=1]"
            echo "  --j1=VALUE      J1 coupling [default: 1.0]"
            echo "  --j2=VALUE      J2 coupling [default: 0.3]"
            echo "  --reps=N        Number of repetitions [default: 10]"
            echo "  --maxiter=N     Maximum iterations [default: 5000]"
            echo "  --seeds=N       Number of seeds [default: 6]"
            echo "  --procs=N       Number of processes [default: 6]"
            echo "  --load-e0=PATH  Load E0 from file"
            echo "  --save-e0-only  Only compute and save E0"
            echo "  --help          Show this help message"
            echo ""
            echo "Examples:"
            echo "  # Compute E0 only with good parameters and save it"
            echo "  ./run_vqd.sh --lattice=L=1 --j1=1.0 --j2=0.3 --reps=10 --maxiter=5000 --seeds=6 --save-e0-only"
            echo ""
            echo "  # Use saved E0 to compute E1 and E2"
            echo "  ./run_vqd.sh --lattice=L=1 --j1=1.0 --j2=0.3 --reps=10 --maxiter=500 --seeds=2 --load-e0=./kmh_lieb_module/results/ed_vqd_L1_20250203_123456/e0_state.pkl"
            echo ""
            echo "  # Full computation (E0, E1, E2)"
            echo "  ./run_vqd.sh --lattice=L=1 --j1=1.0 --j2=0.3 --reps=10 --maxiter=5000 --seeds=6"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg"
            echo "Use --help for usage information"
            exit 1
            ;;
    esac
done

# Build command
CMD="cd /home/annie/VQE-lieb && python -m kmh_lieb_module.verify_ed_vs_vqd $LATTICE $J1 $J2 $REPS $MAXITER $SEEDS $PROCS"

if [ -n "$LOAD_E0" ]; then
    CMD="$CMD --load-e0=$LOAD_E0"
fi

if [ -n "$SAVE_E0_ONLY" ]; then
    CMD="$CMD $SAVE_E0_ONLY"
fi

# Print configuration
echo "========================================================================"
echo "VQD Configuration"
echo "========================================================================"
echo "Lattice:      $LATTICE"
echo "J1:           $J1"
echo "J2:           $J2"
echo "Reps:         $REPS"
echo "Max Iter:     $MAXITER"
echo "Seeds:        $SEEDS"
echo "Processes:    $PROCS"
if [ -n "$LOAD_E0" ]; then
    echo "Load E0:      $LOAD_E0"
fi
if [ -n "$SAVE_E0_ONLY" ]; then
    echo "Mode:         Save E0 only"
fi
echo "========================================================================"
echo ""
echo "Running command:"
echo "$CMD"
echo ""

# Execute
eval $CMD

