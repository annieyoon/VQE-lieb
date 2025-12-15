#!/bin/bash

# VQD reps sweep 스크립트
# lattice: L1, J2=0.5, max_iterations=10000, num_seeds=6
# reps를 1,2,4,6,8,10으로 순차적으로 계산

set -e  # Exit on error

# Fixed parameters
LATTICE="L=1"
J1="1.0"
J2="0.5"
MAXITER="5000"
SEEDS="3"
PROCS="3"

# Reps values to sweep
REPS_VALUES=(1 2 4 6 8 10)

# Base directory for results
BASE_RESULTS_DIR="kmh_lieb_module/results"

# Print configuration
echo "========================================================================"
echo "VQD Reps Sweep Configuration"
echo "========================================================================"
echo "Lattice:      $LATTICE"
echo "J1:           $J1"
echo "J2:           $J2"
echo "Max Iter:     $MAXITER"
echo "Seeds:        $SEEDS"
echo "Processes:    $PROCS"
echo "Reps values:  ${REPS_VALUES[@]}"
echo "========================================================================"
echo ""

# Loop over reps values
for REPS in "${REPS_VALUES[@]}"; do
    echo ""
    echo "========================================================================"
    echo "Starting computation for reps=$REPS"
    echo "========================================================================"
    echo ""
    
    # Create custom results directory name
    TIMESTAMP=$(date +"%Y%m%d_%H%M%S")
    RESULTS_DIR="${BASE_RESULTS_DIR}/ed_vqd_L1_J2=${J2}_reps=${REPS}_${TIMESTAMP}"
    
    # Build command
    CMD="cd /home/annie/VQE-lieb && python -m kmh_lieb_module.1-run $LATTICE $J1 $J2 $REPS $MAXITER $SEEDS $PROCS"
    
    echo "Results will be saved to: $RESULTS_DIR"
    echo "Running command:"
    echo "$CMD"
    echo ""
    
    # Execute
    eval $CMD
    
    # Check if execution was successful
    if [ $? -eq 0 ]; then
        echo ""
        echo "✅ Successfully completed reps=$REPS"
        echo ""
    else
        echo ""
        echo "❌ Failed at reps=$REPS"
        echo "Stopping sweep."
        exit 1
    fi
    
    # Add a separator between runs
    echo ""
    echo "========================================================================"
    echo "Completed reps=$REPS"
    echo "========================================================================"
    echo ""
    
    # Optional: Add a short delay between runs
    sleep 2
done

echo ""
echo "========================================================================"
echo "🎉 All reps sweep completed successfully!"
echo "========================================================================"
echo ""
echo "Summary:"
echo "  Lattice: $LATTICE"
echo "  J1: $J1"
echo "  J2: $J2"
echo "  Reps values: ${REPS_VALUES[@]}"
echo "  Results saved in: $BASE_RESULTS_DIR"
echo ""
echo "Results directories:"
for REPS in "${REPS_VALUES[@]}"; do
    echo "  - reps=$REPS: ed_vqd_L1_J2=${J2}_reps=${REPS}_*"
done
echo ""

