#!/bin/bash

# J2 Sweep Script for VQD Calculations
# =====================================
# L=1, J1=1.0, J2=[0.1, 0.2, ..., 0.9]
# maxiter=5000, seeds=3, procs=3, states=2 (ground + 1st excited)
#
# Usage: ./run_j2_sweep.sh

set -e  # Exit on error

echo "======================================================================"
echo "Starting J2 Sweep for VQD Calculations"
echo "======================================================================"
echo "Parameters:"
echo "  L = 1"
echo "  J1 = 1.0"
echo "  J2 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]"
echo "  maxiter = 5000"
echo "  seeds = 3"
echo "  procs = 3"
echo "  states = 2 (ground + 1st excited)"
echo "======================================================================"
echo ""

# Run the Python script
python run_j2_sweep.py

echo ""
echo "======================================================================"
echo "J2 Sweep completed!"
echo "======================================================================"

