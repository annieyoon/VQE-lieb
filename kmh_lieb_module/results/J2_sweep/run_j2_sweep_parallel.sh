#!/bin/bash

# J2 Sweep Script for VQD Calculations - PARALLEL VERSION
# =========================================================
# L=1, J1=1.0, J2=[0.1, 0.2, ..., 0.9]
# maxiter=5000, seeds=3, procs=3, states=2 (ground + 1st excited)
#
# All J2 values are computed in PARALLEL for maximum speed.
# WARNING: This will use 9 × 3 = 27 parallel processes!
#
# Usage: ./run_j2_sweep_parallel.sh

set -e  # Exit on error

echo "======================================================================"
echo "Starting J2 Sweep for VQD Calculations - PARALLEL VERSION"
echo "======================================================================"
echo "Parameters:"
echo "  L = 1"
echo "  J1 = 1.0"
echo "  J2 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]"
echo "  maxiter = 5000"
echo "  seeds = 3"
echo "  procs per J2 = 3"
echo "  Total parallel processes = 9 × 3 = 27"
echo "  states = 2 (ground + 1st excited)"
echo "======================================================================"
echo ""
echo "⚠️  WARNING: This will use significant CPU and memory resources!"
echo ""

# Run the Python script
python run_j2_sweep_parallel.py

echo ""
echo "======================================================================"
echo "J2 Sweep completed!"
echo "======================================================================"

