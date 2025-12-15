#!/usr/bin/env python3
"""
VQD reps sweep with parallel execution
각 reps 값을 병렬로 실행합니다.
"""

import os
import sys
from datetime import datetime
from multiprocessing import Process, Queue
import time

# Add module path
sys.path.insert(0, os.path.dirname(__file__))

from kmh_lieb_module.kmh_j1j2_lieb_minimal import *


def run_single_reps(reps, lattice_size, J1, J2, maxiter, num_seeds, num_processes, results_queue):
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
    results_queue : Queue
        Queue to store results
    """
    try:
        # Import here to avoid issues with multiprocessing
        from kmh_lieb_module.run_s0 import compare_ed_vqd
        
        # Create custom results directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_dir = os.path.join(os.path.dirname(__file__), 'kmh_lieb_module', 'results')
        results_dir = os.path.join(base_dir, f"ed_vqd_{lattice_size.replace('=', '')}_J2={J2}_reps={reps}_{timestamp}")
        
        print(f"\n{'='*70}")
        print(f"[reps={reps}] Starting computation")
        print(f"{'='*70}")
        print(f"Results directory: {results_dir}")
        print(f"Parameters: J1={J1}, J2={J2}, maxiter={maxiter}, seeds={num_seeds}, procs={num_processes}")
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
            num_processes=num_processes
        )
        elapsed_time = time.time() - start_time
        
        print(f"\n{'='*70}")
        print(f"[reps={reps}] ✅ Completed successfully in {elapsed_time:.1f} seconds")
        print(f"{'='*70}\n")
        
        # Store results in queue
        results_queue.put({
            'reps': reps,
            'success': True,
            'results_dir': results_dir,
            'elapsed_time': elapsed_time,
            'energies': {
                'E0': results['VQD']['E0'],
                'E1': results['VQD']['E1'],
                'E2': results['VQD']['E2']
            }
        })
        
    except Exception as e:
        print(f"\n{'='*70}")
        print(f"[reps={reps}] ❌ Failed with error: {e}")
        print(f"{'='*70}\n")
        
        results_queue.put({
            'reps': reps,
            'success': False,
            'error': str(e)
        })


def main():
    # Fixed parameters
    LATTICE = "L=1"
    J1 = 1.0
    J2 = 0.5
    MAXITER = 5000
    SEEDS = 3
    PROCS = 3
    
    # Reps values to sweep
    REPS_VALUES = [1, 2, 4, 6, 8, 10]
    
    # Print configuration
    print("="*70)
    print("VQD Reps Sweep - Parallel Execution")
    print("="*70)
    print(f"Lattice:      {LATTICE}")
    print(f"J1:           {J1}")
    print(f"J2:           {J2}")
    print(f"Max Iter:     {MAXITER}")
    print(f"Seeds:        {SEEDS}")
    print(f"Processes per reps: {PROCS}")
    print(f"Reps values:  {REPS_VALUES}")
    print(f"Total parallel processes: {len(REPS_VALUES)} reps × {PROCS} procs = {len(REPS_VALUES) * PROCS}")
    print("="*70)
    print()
    
    # Create queue for results
    results_queue = Queue()
    
    # Create and start processes for each reps value
    processes = []
    start_time = time.time()
    
    for reps in REPS_VALUES:
        p = Process(
            target=run_single_reps,
            args=(reps, LATTICE, J1, J2, MAXITER, SEEDS, PROCS, results_queue)
        )
        p.start()
        processes.append(p)
        print(f"Started process for reps={reps} (PID: {p.pid})")
        time.sleep(1)  # Small delay to avoid race conditions in output
    
    print(f"\n{'='*70}")
    print(f"All {len(REPS_VALUES)} processes started. Waiting for completion...")
    print(f"{'='*70}\n")
    
    # Wait for all processes to complete
    for p in processes:
        p.join()
    
    total_elapsed = time.time() - start_time
    
    # Collect results from queue
    all_results = []
    while not results_queue.empty():
        all_results.append(results_queue.get())
    
    # Sort by reps value
    all_results.sort(key=lambda x: x['reps'])
    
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
            print(f"           E0={result['energies']['E0']:.6f}, E1={result['energies']['E1']:.6f}, E2={result['energies']['E2']:.6f}")
            print(f"           {result['results_dir']}")
        else:
            print(f"reps={result['reps']:2d}: ❌ Failed - {result['error']}")
    
    print("="*70)


if __name__ == "__main__":
    main()

