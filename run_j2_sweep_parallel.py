"""
J2 Sweep Script for VQD Calculations - PARALLEL VERSION
========================================================
L=1, J1=1.0, J2=[0.1, 0.2, ..., 0.9]
maxiter=5000, seeds=3, procs=3, states=2 (ground + 1st excited)

All J2 values are computed in PARALLEL for maximum speed.

Results are saved in: results/J2_sweep_parallel/J2_{value}/
"""

import os
import sys
import numpy as np
from datetime import datetime
from multiprocessing import Process, Queue
import time

try:
    from kmh_lieb_module.run_s0 import compare_ed_vqd
except ModuleNotFoundError:
    sys.path.insert(0, os.path.dirname(__file__))
    from kmh_lieb_module.run_s0 import compare_ed_vqd


def run_single_j2(J2, base_results_dir, log_file, results_queue, LATTICE, J1, REPS, MAXITER, SEEDS, PROCS):
    """
    Run VQD calculation for a single J2 value.
    This function will be executed in a separate process.
    """
    try:
        print(f"\n{'='*70}")
        print(f"[J2={J2:.1f}] Starting computation in parallel process")
        print(f"{'='*70}\n")
        
        # Create directory for this J2 value
        j2_dir = os.path.join(base_results_dir, f"J2_{J2:.1f}")
        os.makedirs(j2_dir, exist_ok=True)
        
        # Run VQD calculation
        results, save_paths = compare_ed_vqd(
            lattice_size=LATTICE,
            J1=J1,
            J2=J2,
            reps=REPS,
            maxiter=MAXITER,
            save_results=True,
            results_dir=j2_dir,
            num_seeds=SEEDS,
            num_processes=PROCS
        )
        
        # Extract energies
        E0_ED = results['ED']['E0']
        E1_ED = results['ED']['E1']
        E0_VQD = results['VQD']['E0']
        E1_VQD = results['VQD']['E1']
        
        # Store results
        result_entry = {
            'J2': J2,
            'E0_ED': E0_ED,
            'E1_ED': E1_ED,
            'E0_VQD': E0_VQD,
            'E1_VQD': E1_VQD,
            'Gap_ED': E1_ED - E0_ED,
            'Gap_VQD': E1_VQD - E0_VQD,
            'E0_diff': abs(E0_ED - E0_VQD),
            'E1_diff': abs(E1_ED - E1_VQD),
            'status': 'success'
        }
        
        # Put result in queue
        results_queue.put(result_entry)
        
        # Log this result
        with open(log_file, 'a') as f:
            f.write(f"J2 = {J2:.1f}\n")
            f.write(f"  E0 (ED):  {E0_ED:.8f}\n")
            f.write(f"  E0 (VQD): {E0_VQD:.8f}\n")
            f.write(f"  E0 diff:  {abs(E0_ED - E0_VQD):.8f}\n")
            f.write(f"  E1 (ED):  {E1_ED:.8f}\n")
            f.write(f"  E1 (VQD): {E1_VQD:.8f}\n")
            f.write(f"  E1 diff:  {abs(E1_ED - E1_VQD):.8f}\n")
            f.write(f"  Gap (ED): {E1_ED - E0_ED:.8f}\n")
            f.write(f"  Gap (VQD): {E1_VQD - E0_VQD:.8f}\n")
            f.write(f"  Status: ✅ Success\n\n")
        
        print(f"\n✅ J2 = {J2:.1f} completed successfully")
        print(f"   Results saved in: {j2_dir}")
        
    except Exception as e:
        print(f"\n❌ J2 = {J2:.1f} failed with error: {e}")
        
        # Put error result in queue
        result_entry = {
            'J2': J2,
            'status': 'failed',
            'error': str(e)
        }
        results_queue.put(result_entry)
        
        with open(log_file, 'a') as f:
            f.write(f"J2 = {J2:.1f}\n")
            f.write(f"  Status: ❌ Failed - {str(e)}\n\n")


def run_j2_sweep_parallel():
    """
    Run VQD calculations for J2 sweep from 0.1 to 0.9 in PARALLEL
    """
    # Fixed parameters
    LATTICE = "L=1"
    J1 = 1.0
    J2_VALUES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    MAXITER = 5000
    SEEDS = 3
    PROCS = 3
    REPS = 10  # Default reps value
    
    # Create base results directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_results_dir = os.path.join("kmh_lieb_module", "results", f"J2_sweep_parallel_{timestamp}")
    os.makedirs(base_results_dir, exist_ok=True)
    
    # Create summary log file
    log_file = os.path.join(base_results_dir, "sweep_log.txt")
    
    print("="*70)
    print("VQD J2 Sweep - PARALLEL Execution")
    print("="*70)
    print(f"Lattice:      {LATTICE}")
    print(f"J1:           {J1}")
    print(f"J2 values:    {J2_VALUES}")
    print(f"Reps:         {REPS}")
    print(f"Max Iter:     {MAXITER}")
    print(f"Seeds:        {SEEDS}")
    print(f"Processes per J2: {PROCS}")
    print(f"Total parallel J2 values: {len(J2_VALUES)}")
    print(f"Total parallel processes: {len(J2_VALUES)} J2 × {PROCS} procs = {len(J2_VALUES) * PROCS}")
    print(f"Results dir:  {base_results_dir}")
    print("="*70)
    print()

    # Write header to log file
    with open(log_file, 'w') as f:
        f.write("="*70 + "\n")
        f.write("VQD J2 Sweep Results - PARALLEL EXECUTION\n")
        f.write("="*70 + "\n")
        f.write(f"Lattice: {LATTICE}\n")
        f.write(f"J1: {J1}\n")
        f.write(f"Reps: {REPS}\n")
        f.write(f"Max Iterations: {MAXITER}\n")
        f.write(f"Seeds: {SEEDS}\n")
        f.write(f"Processes per J2: {PROCS}\n")
        f.write(f"Total parallel J2 values: {len(J2_VALUES)}\n")
        f.write(f"Total parallel processes: {len(J2_VALUES) * PROCS}\n")
        f.write(f"Timestamp: {timestamp}\n")
        f.write("="*70 + "\n\n")

    # Create queue for results
    results_queue = Queue()

    # Create and start processes for each J2 value
    processes = []
    start_time = time.time()

    print(f"Starting {len(J2_VALUES)} parallel processes...")
    print(f"{'='*70}\n")

    for J2 in J2_VALUES:
        p = Process(
            target=run_single_j2,
            args=(J2, base_results_dir, log_file, results_queue, LATTICE, J1, REPS, MAXITER, SEEDS, PROCS)
        )
        p.start()
        processes.append(p)
        print(f"✓ Started process for J2 = {J2:.1f}")

    print(f"\n{'='*70}")
    print(f"All {len(J2_VALUES)} processes started!")
    print(f"Waiting for completion...")
    print(f"{'='*70}\n")

    # Wait for all processes to complete
    for p in processes:
        p.join()

    end_time = time.time()
    elapsed_time = end_time - start_time

    print(f"\n{'='*70}")
    print(f"All processes completed!")
    print(f"Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)")
    print(f"{'='*70}\n")

    # Collect results from queue
    all_results = []
    while not results_queue.empty():
        result = results_queue.get()
        if result['status'] == 'success':
            all_results.append(result)

    # Sort results by J2 value
    all_results.sort(key=lambda x: x['J2'])

    # Create summary CSV file
    print(f"Creating summary CSV file...")

    summary_csv = os.path.join(base_results_dir, "summary_j2_sweep.csv")
    with open(summary_csv, 'w') as f:
        # Write header
        f.write("J2,E0_ED,E1_ED,E0_VQD,E1_VQD,Gap_ED,Gap_VQD,E0_diff,E1_diff\n")

        # Write data
        for result in all_results:
            f.write(f"{result['J2']:.1f},")
            f.write(f"{result['E0_ED']:.8f},")
            f.write(f"{result['E1_ED']:.8f},")
            f.write(f"{result['E0_VQD']:.8f},")
            f.write(f"{result['E1_VQD']:.8f},")
            f.write(f"{result['Gap_ED']:.8f},")
            f.write(f"{result['Gap_VQD']:.8f},")
            f.write(f"{result['E0_diff']:.8f},")
            f.write(f"{result['E1_diff']:.8f}\n")

    print(f"✅ Summary CSV created: {summary_csv}")

    # Final summary to log
    with open(log_file, 'a') as f:
        f.write("="*70 + "\n")
        f.write("SWEEP COMPLETED\n")
        f.write("="*70 + "\n")
        f.write(f"Total J2 values processed: {len(all_results)}/{len(J2_VALUES)}\n")
        f.write(f"Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)\n")
        f.write(f"Summary CSV: {summary_csv}\n")
        f.write("="*70 + "\n")

    print(f"\n{'='*70}")
    print("J2 SWEEP COMPLETED!")
    print(f"{'='*70}")
    print(f"Total J2 values processed: {len(all_results)}/{len(J2_VALUES)}")
    print(f"Total time: {elapsed_time/60:.2f} minutes ({elapsed_time:.2f} seconds)")
    print(f"Results directory: {base_results_dir}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Log file: {log_file}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    run_j2_sweep_parallel()

