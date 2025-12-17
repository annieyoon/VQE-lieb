"""
J2 Sweep Script for VQD Calculations - PARALLEL VERSION WITH CORE LIMIT
========================================================================
L=1, J1=1.0, J2=[0.1, 0.2, ..., 0.9]
maxiter=5000, seeds=3, procs=3, states=2 (ground + 1st excited)

All J2 values are computed in PARALLEL with LIMITED number of cores.

Results are saved in:
  - results/J2_sweep_s0_parallel/J2_{value}/  (singlet initialization)
  - results/J2_sweep_s1_parallel/J2_{value}/  (triplet initialization)
"""

import os
import sys
import numpy as np
from datetime import datetime
from multiprocessing import Pool
import time

try:
    from kmh_lieb_module.run_s0 import compare_ed_vqd as compare_ed_vqd_s0
    from kmh_lieb_module.run_s1 import compare_ed_vqd as compare_ed_vqd_s1
except ModuleNotFoundError:
    sys.path.insert(0, os.path.dirname(__file__))
    from kmh_lieb_module.run_s0 import compare_ed_vqd as compare_ed_vqd_s0
    from kmh_lieb_module.run_s1 import compare_ed_vqd as compare_ed_vqd_s1


def run_single_j2(args):
    """
    Run VQD calculation for a single J2 value with BOTH s0 and s1.
    This function will be executed in a separate process.

    Parameters:
    -----------
    args : tuple
        (J2, base_results_dir_s0, base_results_dir_s1, log_file, LATTICE, J1, REPS, MAXITER, SEEDS, PROCS)
    """
    J2, base_results_dir_s0, base_results_dir_s1, log_file, LATTICE, J1, REPS, MAXITER, SEEDS, PROCS = args

    try:
        print(f"\n{'='*70}")
        print(f"[J2={J2:.1f}] Starting computation in parallel process")
        print(f"{'='*70}\n")

        # ========== Run s0 (singlet initialization) ==========
        print(f"[J2={J2:.1f}] Running s0 (singlet initialization)...")
        j2_dir_s0 = os.path.join(base_results_dir_s0, f"J2_{J2:.1f}")
        os.makedirs(j2_dir_s0, exist_ok=True)

        # Use num_processes=1 to avoid nested multiprocessing issues
        # (outer Pool handles J2 parallelization, inner runs sequentially)
        results_s0, save_paths_s0 = compare_ed_vqd_s0(
            lattice_size=LATTICE,
            J1=J1,
            J2=J2,
            reps=REPS,
            maxiter=MAXITER,
            save_results=True,
            results_dir=j2_dir_s0,
            num_seeds=SEEDS,
            num_processes=1  # Sequential to avoid nested multiprocessing
        )

        # ========== Run s1 (triplet initialization) ==========
        print(f"[J2={J2:.1f}] Running s1 (triplet initialization)...")
        j2_dir_s1 = os.path.join(base_results_dir_s1, f"J2_{J2:.1f}")
        os.makedirs(j2_dir_s1, exist_ok=True)

        results_s1, save_paths_s1 = compare_ed_vqd_s1(
            lattice_size=LATTICE,
            J1=J1,
            J2=J2,
            reps=REPS,
            maxiter=MAXITER,
            save_results=True,
            results_dir=j2_dir_s1,
            num_seeds=SEEDS,
            num_processes=1  # Sequential to avoid nested multiprocessing
        )

        # Extract energies from both s0 and s1
        E0_ED = results_s0['ED']['E0']  # ED is same for both
        E1_ED = results_s0['ED']['E1']

        E0_VQD_s0 = results_s0['VQD']['E0']
        E1_VQD_s0 = results_s0['VQD']['E1']

        E0_VQD_s1 = results_s1['VQD']['E0']
        E1_VQD_s1 = results_s1['VQD']['E1']

        # Store results
        result_entry = {
            'J2': J2,
            'E0_ED': E0_ED,
            'E1_ED': E1_ED,
            # s0 results
            'E0_VQD_s0': E0_VQD_s0,
            'E1_VQD_s0': E1_VQD_s0,
            'Gap_ED': E1_ED - E0_ED,
            'Gap_VQD_s0': E1_VQD_s0 - E0_VQD_s0,
            'E0_diff_s0': abs(E0_ED - E0_VQD_s0),
            'E1_diff_s0': abs(E1_ED - E1_VQD_s0),
            # s1 results
            'E0_VQD_s1': E0_VQD_s1,
            'E1_VQD_s1': E1_VQD_s1,
            'Gap_VQD_s1': E1_VQD_s1 - E0_VQD_s1,
            'E0_diff_s1': abs(E0_ED - E0_VQD_s1),
            'E1_diff_s1': abs(E1_ED - E1_VQD_s1),
            'status': 'success'
        }

        # Log this result
        with open(log_file, 'a') as f:
            f.write(f"J2 = {J2:.1f}\n")
            f.write(f"  E0 (ED):  {E0_ED:.8f}\n")
            f.write(f"  E1 (ED):  {E1_ED:.8f}\n")
            f.write(f"  Gap (ED): {E1_ED - E0_ED:.8f}\n")
            f.write(f"\n")
            f.write(f"  s0 (singlet):\n")
            f.write(f"    E0 (VQD): {E0_VQD_s0:.8f}, diff: {abs(E0_ED - E0_VQD_s0):.8f}\n")
            f.write(f"    E1 (VQD): {E1_VQD_s0:.8f}, diff: {abs(E1_ED - E1_VQD_s0):.8f}\n")
            f.write(f"    Gap (VQD): {E1_VQD_s0 - E0_VQD_s0:.8f}\n")
            f.write(f"\n")
            f.write(f"  s1 (triplet):\n")
            f.write(f"    E0 (VQD): {E0_VQD_s1:.8f}, diff: {abs(E0_ED - E0_VQD_s1):.8f}\n")
            f.write(f"    E1 (VQD): {E1_VQD_s1:.8f}, diff: {abs(E1_ED - E1_VQD_s1):.8f}\n")
            f.write(f"    Gap (VQD): {E1_VQD_s1 - E0_VQD_s1:.8f}\n")
            f.write(f"  Status: ✅ Success\n\n")

        print(f"\n✅ J2 = {J2:.1f} completed successfully")
        print(f"   s0 results saved in: {j2_dir_s0}")
        print(f"   s1 results saved in: {j2_dir_s1}")

        return result_entry
        
    except Exception as e:
        print(f"\n❌ J2 = {J2:.1f} failed with error: {e}")
        
        # Store error result
        result_entry = {
            'J2': J2,
            'status': 'failed',
            'error': str(e)
        }
        
        with open(log_file, 'a') as f:
            f.write(f"J2 = {J2:.1f}\n")
            f.write(f"  Status: ❌ Failed - {str(e)}\n\n")
        
        return result_entry


def run_j2_sweep_parallel(max_parallel_j2=3):
    """
    Run VQD calculations for J2 sweep from 0.1 to 0.9 in PARALLEL
    Runs BOTH s0 (singlet) and s1 (triplet) for each J2 value.

    Parameters:
    -----------
    max_parallel_j2 : int
        Maximum number of J2 values to compute in parallel (default: 3)
        Total cores used = max_parallel_j2 × PROCS
        Example: max_parallel_j2=3, PROCS=3 → 9 cores max
    """
    # Fixed parameters
    LATTICE = "L=1"
    J1 = 1.0
    J2_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    MAXITER = 5000
    SEEDS = 3
    PROCS = 3
    REPS = 10  # Default reps value

    # Create base results directories for s0 and s1
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_results_dir_s0 = os.path.join("kmh_lieb_module", "results", f"J2_sweep_s0_parallel_{timestamp}")
    base_results_dir_s1 = os.path.join("kmh_lieb_module", "results", f"J2_sweep_s1_parallel_{timestamp}")
    os.makedirs(base_results_dir_s0, exist_ok=True)
    os.makedirs(base_results_dir_s1, exist_ok=True)

    # Create summary log file (shared)
    log_file = os.path.join(base_results_dir_s0, "sweep_log.txt")

    print("="*70)
    print("VQD J2 Sweep - PARALLEL Execution with Core Limit")
    print("Running BOTH s0 (singlet) and s1 (triplet) for each J2")
    print("="*70)
    print(f"Lattice:      {LATTICE}")
    print(f"J1:           {J1}")
    print(f"J2 values:    {J2_VALUES}")
    print(f"Reps:         {REPS}")
    print(f"Max Iter:     {MAXITER}")
    print(f"Seeds:        {SEEDS}")
    print(f"Processes per J2: {PROCS}")
    print(f"Max parallel J2:  {max_parallel_j2}")
    print(f"Max total cores:  {max_parallel_j2 * PROCS}")
    print(f"Results dir s0:  {base_results_dir_s0}")
    print(f"Results dir s1:  {base_results_dir_s1}")
    print("="*70)
    print()

    # Write header to log file
    with open(log_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("VQD J2 Sweep Results - PARALLEL EXECUTION WITH CORE LIMIT\n")
        f.write("Running BOTH s0 (singlet) and s1 (triplet) for each J2\n")
        f.write("="*70 + "\n")
        f.write(f"Lattice: {LATTICE}\n")
        f.write(f"J1: {J1}\n")
        f.write(f"Reps: {REPS}\n")
        f.write(f"Max Iterations: {MAXITER}\n")
        f.write(f"Seeds: {SEEDS}\n")
        f.write(f"Processes per J2: {PROCS}\n")
        f.write(f"Max parallel J2: {max_parallel_j2}\n")
        f.write(f"Max total cores: {max_parallel_j2 * PROCS}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write(f"Results dir s0: {base_results_dir_s0}\n")
        f.write(f"Results dir s1: {base_results_dir_s1}\n")
        f.write("="*70 + "\n\n")

    # Prepare arguments for each J2 value
    args_list = [
        (J2, base_results_dir_s0, base_results_dir_s1, log_file, LATTICE, J1, REPS, MAXITER, SEEDS, PROCS)
        for J2 in J2_VALUES
    ]

    # Run parallel computations with limited cores
    start_time = time.time()

    print(f"Starting parallel computation with max {max_parallel_j2} J2 values at a time...")
    print(f"{'='*70}\n")

    # Use Pool with limited number of processes
    with Pool(processes=max_parallel_j2) as pool:
        all_results = pool.map(run_single_j2, args_list)

    end_time = time.time()
    elapsed_time = end_time - start_time

    print(f"\n{'='*70}")
    print(f"All computations completed!")
    print(f"Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)")
    print(f"{'='*70}\n")

    # Filter successful results
    successful_results = [r for r in all_results if r['status'] == 'success']

    # Sort results by J2 value
    successful_results.sort(key=lambda x: x['J2'])

    # Create summary CSV files (one for s0, one for s1)
    print(f"Creating summary CSV files...")

    summary_csv_s0 = os.path.join(base_results_dir_s0, "summary_j2_sweep_s0.csv")
    summary_csv_s1 = os.path.join(base_results_dir_s1, "summary_j2_sweep_s1.csv")

    # s0 CSV
    with open(summary_csv_s0, 'w') as f:
        # Write header
        f.write("J2,E0_ED,E1_ED,E0_VQD,E1_VQD,Gap_ED,Gap_VQD,E0_diff,E1_diff\n")
        # Write data
        for result in successful_results:
            f.write(f"{result['J2']:.1f},")
            f.write(f"{result['E0_ED']:.8f},")
            f.write(f"{result['E1_ED']:.8f},")
            f.write(f"{result['E0_VQD_s0']:.8f},")
            f.write(f"{result['E1_VQD_s0']:.8f},")
            f.write(f"{result['Gap_ED']:.8f},")
            f.write(f"{result['Gap_VQD_s0']:.8f},")
            f.write(f"{result['E0_diff_s0']:.8f},")
            f.write(f"{result['E1_diff_s0']:.8f}\n")

    # s1 CSV
    with open(summary_csv_s1, 'w') as f:
        # Write header
        f.write("J2,E0_ED,E1_ED,E0_VQD,E1_VQD,Gap_ED,Gap_VQD,E0_diff,E1_diff\n")
        # Write data
        for result in successful_results:
            f.write(f"{result['J2']:.1f},")
            f.write(f"{result['E0_ED']:.8f},")
            f.write(f"{result['E1_ED']:.8f},")
            f.write(f"{result['E0_VQD_s1']:.8f},")
            f.write(f"{result['E1_VQD_s1']:.8f},")
            f.write(f"{result['Gap_ED']:.8f},")
            f.write(f"{result['Gap_VQD_s1']:.8f},")
            f.write(f"{result['E0_diff_s1']:.8f},")
            f.write(f"{result['E1_diff_s1']:.8f}\n")

    print(f"✅ Summary CSV created:")
    print(f"   s0: {summary_csv_s0}")
    print(f"   s1: {summary_csv_s1}")

    # Final summary to log
    with open(log_file, 'a') as f:
        f.write("="*70 + "\n")
        f.write("SWEEP COMPLETED\n")
        f.write("="*70 + "\n")
        f.write(f"Total J2 values processed: {len(successful_results)}/{len(J2_VALUES)}\n")
        f.write(f"Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)\n")
        f.write(f"Summary CSV s0: {summary_csv_s0}\n")
        f.write(f"Summary CSV s1: {summary_csv_s1}\n")
        f.write("="*70 + "\n")

    print(f"\n{'='*70}")
    print("J2 SWEEP COMPLETED!")
    print(f"{'='*70}")
    print(f"Total J2 values processed: {len(successful_results)}/{len(J2_VALUES)}")
    print(f"Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)")
    print(f"Results directory s0: {base_results_dir_s0}")
    print(f"Results directory s1: {base_results_dir_s1}")
    print(f"Summary CSV s0: {summary_csv_s0}")
    print(f"Summary CSV s1: {summary_csv_s1}")
    print(f"Log file: {log_file}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    import sys

    # Parse command line argument for max parallel J2
    if len(sys.argv) > 1:
        max_parallel_j2 = int(sys.argv[1])
    else:
        max_parallel_j2 = 3  # Default: 3 J2 values in parallel

    print(f"\n{'='*70}")
    print(f"Running J2 sweep with max {max_parallel_j2} parallel J2 values")
    print(f"Total cores will be limited to: {max_parallel_j2 * 3}")
    print(f"{'='*70}\n")

    run_j2_sweep_parallel(max_parallel_j2=max_parallel_j2)

