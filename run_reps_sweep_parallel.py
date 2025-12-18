#!/usr/bin/env python3
"""
VQD reps sweep with sequential execution
각 reps 값을 순차적으로 실행하되, 각 reps 내에서는 병렬로 실행합니다.
"""

import os
import sys
from datetime import datetime
import time

# Add module path
sys.path.insert(0, os.path.dirname(__file__))

from kmh_lieb_module.kmh_j1j2_lieb_minimal import *


def run_single_reps(reps, lattice_size, J1, J2, maxiter, num_seeds, num_processes, num_states=2):
    """
    Run VQD for a single reps value.

    Parameters:
    -----------
    reps : int
        Number of repetitions in ansatz
    lattice_size : str
        Lattice size ('L=1', 'L=2', or 'L=4')
    J1 : float
        Nearest-neighbor coupling
    J2 : float
        Next-nearest-neighbor coupling
    maxiter : int
        Maximum iterations
    num_seeds : int
        Number of seeds per level
    num_processes : int
        Number of processes for parallel seed optimization
    num_states : int
        Number of states to compute (default: 2 for E0, E1)

    Returns:
    --------
    dict : Results dictionary with success status and energies
    """
    try:
        # Import here to avoid issues with multiprocessing
        from kmh_lieb_module.run_s1 import compare_ed_vqd

        # Create custom results directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.join(os.path.dirname(__file__), 'kmh_lieb_module', 'results')
        results_dir = os.path.join(base_dir, f"ed_vqd_{lattice_size.replace('=', '')}_J2={J2}_reps={reps}_{timestamp}")

        print(f"\n{'='*70}")
        print(f"[reps={reps}] Starting computation")
        print(f"{'='*70}")
        print(f"Results directory: {results_dir}")
        print(f"Parameters: J1={J1}, J2={J2}, maxiter={maxiter}, seeds={num_seeds}, procs={num_processes}")
        print(f"Number of states: {num_states} (E0, E1)")
        print(f"{'='*70}\n")

        # Run VQD
        start_time = time.time()
        results, save_paths = compare_ed_vqd(
            lattice_size=lattice_size,
            J1=J1,
            J2=J2,
            reps=reps,
            maxiter=maxiter,
            save_results=True,
            results_dir=results_dir,
            num_seeds=num_seeds,
            num_processes=num_processes,
            num_states=num_states
        )
        elapsed_time = time.time() - start_time

        print(f"\n{'='*70}")
        print(f"[reps={reps}] ✅ Completed successfully in {elapsed_time:.1f} seconds")
        print(f"{'='*70}\n")

        # Store results
        result_dict = {
            'reps': reps,
            'success': True,
            'results_dir': results_dir,
            'elapsed_time': elapsed_time,
            'energies': {
                'E0': results['VQD']['E0'],
                'E1': results['VQD']['E1']
            }
        }

        return result_dict

    except Exception as e:
        print(f"\n{'='*70}")
        print(f"[reps={reps}] ❌ Failed with error: {e}")
        print(f"{'='*70}\n")

        return {
            'reps': reps,
            'success': False,
            'error': str(e)
        }


def main():
    # Fixed parameters
    LATTICE = "L=1"
    J1 = 1.0
    J2 = 0.3
    MAXITER = 10000#5000
    SEEDS = 3
    PROCS = 3
    NUM_STATES = 1  # Only compute E0 #and E1

    # Reps values to sweep
    REPS_VALUES = [1, 2, 4, 6, 8, 10]

    # Print configuration
    print("="*70)
    print("VQD Reps Sweep - Sequential Execution")
    print("="*70)
    print(f"Lattice:      {LATTICE}")
    print(f"J1:           {J1}")
    print(f"J2:           {J2}")
    print(f"Max Iter:     {MAXITER}")
    print(f"Seeds:        {SEEDS}")
    print(f"Processes per reps: {PROCS}")
    print(f"Number of states:   {NUM_STATES} (E0, E1)")
    print(f"Reps values:  {REPS_VALUES}")
    print(f"Execution mode: Sequential (one reps at a time)")
    print("="*70)
    print()

    # Store results
    all_results = []
    start_time = time.time()

    # Run each reps value sequentially
    for i, reps in enumerate(REPS_VALUES, 1):
        print(f"\n{'#'*70}")
        print(f"# Processing reps={reps} ({i}/{len(REPS_VALUES)})")
        print(f"{'#'*70}\n")

        result = run_single_reps(
            reps=reps,
            lattice_size=LATTICE,
            J1=J1,
            J2=J2,
            maxiter=MAXITER,
            num_seeds=SEEDS,
            num_processes=PROCS,
            num_states=NUM_STATES
        )
        all_results.append(result)

    total_elapsed = time.time() - start_time

    # Print summary
    print("\n" + "="*70)
    print("🎉 All computations completed!")
    print("="*70)
    print(f"Total time: {total_elapsed:.1f} seconds ({total_elapsed/60:.1f} minutes)")
    print()
    print("Summary:")
    print("-" * 70)

    for result in all_results:
        if result['success']:
            print(f"reps={result['reps']:2d}: ✅ Success ({result['elapsed_time']:.1f}s)")
            print(f"           E0={result['energies']['E0']:.6f}, E1={result['energies']['E1']:.6f}")
            print(f"           {result['results_dir']}")
        else:
            print(f"reps={result['reps']:2d}: ❌ Failed - {result['error']}")

    print("="*70)


if __name__ == "__main__":
    main()

