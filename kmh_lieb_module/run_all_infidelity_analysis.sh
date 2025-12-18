#!/bin/bash

# Run infidelity analysis for all three J2 values

echo "=========================================="
echo "Running infidelity analysis for J2=0.3"
echo "=========================================="
python kmh_lieb_module/6-analyze_infidelity_vs_reps.py kmh_lieb_module/results/ed_vqd_L1_J2=0.3_s=1_repsSweep_iter10000

echo ""
echo "=========================================="
echo "Running infidelity analysis for J2=0.5"
echo "=========================================="
python kmh_lieb_module/6-analyze_infidelity_vs_reps.py kmh_lieb_module/results/ed_vqd_L1_J2=0.5_s=1_repsSweep_iter10000

echo ""
echo "=========================================="
echo "Running infidelity analysis for J2=0.7"
echo "=========================================="
python kmh_lieb_module/6-analyze_infidelity_vs_reps.py kmh_lieb_module/results/ed_vqd_L1_J2=0.7_s=1_repsSweep_iter10000

echo ""
echo "=========================================="
echo "All analyses complete!"
echo "=========================================="

