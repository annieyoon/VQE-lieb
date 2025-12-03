"""
ED vs VQD 검증 스크립트
ED (Exact Diagonalization)와 VQD (Variational Quantum Deflation) 결과를 비교합니다.
"""

try:
    from kmh_lieb_module.kmh_j1j2_lieb_minimal import *
except ModuleNotFoundError:
    from kmh_j1j2_lieb_minimal import *
import numpy as np
import pickle
import os
import csv
from datetime import datetime
from multiprocessing import cpu_count, get_context
from functools import partial
from qiskit_algorithms.optimizers import SLSQP
import os

def get_lattice_config(lattice_size):
    """
    Get lattice configuration for different sizes.

    Parameters:
    -----------
    lattice_size : str
        'L=1', 'L=2', or 'L=4'

    Returns:
    --------
    tuple : (pos, edges, mixer_layers, pairs)
    """
    if lattice_size == 'L=1':
        pos, edges = pos1, E1
        mixer_layers = [[(0,1), (5,6)],
                        [(0,3), (2,4)],
                        [(1,2), (6,7)],
                        [(3,5), (4,7)]]
        pairs = custom_vbs_pairing('L=1')

    elif lattice_size == 'L=2':
        pos, edges = pos2, E2
        mixer_layers = [[(0,1), (2,3), (8,9), (10,11)],
                    [(1,2), (3,4), (9,10), (11,12)],
                    [(0,5), (2,6), (4,7)],
                    [(5,8), (6,10), (7,12)]]
        pairs = custom_vbs_pairing('L=2')

    elif lattice_size == 'L=4':
        pos, edges = pos4, E4
        # Define mixer layers for L=4 (based on lattice structure)
        mixer_layers = [[(0,1), (2,3), (8,9), (10,11), (16,17), (18,19)],
                    [(1,2), (3,4), (9,10), (11,12), (17,18), (19,20)],
                    [(0,5), (2,6), (4,7), (8,13), (10,14), (12,15)],
                    [(5,8), (6,10), (7,12), (13,16), (14,18), (15,20)]]
        pairs = custom_vbs_pairing('L=4')

    else:
        raise ValueError(f"Unknown lattice size: {lattice_size}. Must be 'L=1', 'L=2', or 'L=4'")

    return pos, edges, mixer_layers, pairs


def run_vqd_single_level(seed, level, H_spin, ans, maxiter, prev_results, beta=50.0, initial_point=None):
    """
    Run VQD for a single level with a single seed.

    Parameters:
    -----------
    seed : int
        Random seed for this run
    level : int
        Energy level (0 for ground state, 1 for first excited, etc.)
    H_spin : SparsePauliOp
        Hamiltonian operator
    ans : QuantumCircuit
        Ansatz circuit
    maxiter : int
        Maximum iterations
    prev_results : list of dict
        Previous level results (each with 'params' and 'circuit')
    beta : float
        Deflation strength parameter
    initial_point : array-like, optional
        Initial parameter values

    Returns:
    --------
    dict : {'energy': float, 'params': array, 'seed': int, 'level': int, 'iterations': int}
    """
    import sys
    import os
    from qiskit_algorithms.optimizers import COBYLA
    from qiskit_algorithms.minimum_eigensolvers import VQE
    from qiskit.primitives import StatevectorEstimator, StatevectorSampler
    from qiskit_algorithms.state_fidelities import ComputeUncompute

    # Disable Qiskit internal parallelization to prevent deadlock in multiprocessing
    os.environ['QISKIT_IN_PARALLEL'] = 'TRUE'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    estimator = StatevectorEstimator(seed=seed)

    # Create fidelity inside the function (for pickling)
    sampler = StatevectorSampler(seed=seed)
    fidelity = ComputeUncompute(sampler)

    # Track iterations
    iteration_count = [0]
    last_energy = [None]

    # VQE callback (different signature than scipy COBYLA)
    def vqe_callback(eval_count, params, value, meta):
        iteration_count[0] = eval_count
        last_energy[0] = value
        # Print progress every 50 iterations
        if eval_count % 50 == 0 or eval_count == 1:
            print(f"        [Seed {seed}] Iter {eval_count:4d}: E = {value:.6f}", flush=True)

    #opt = COBYLA(maxiter=maxiter)
    opt = SLSQP(maxiter=maxiter)

    if level == 0:
        # Ground state - standard VQE
        vqe = VQE(estimator, ans, opt, initial_point=initial_point, callback=vqe_callback)
        result = vqe.compute_minimum_eigenvalue(operator=H_spin)
        energy = float(np.real(result.eigenvalue))
        params = result.optimal_point
    else:
        # Excited state - VQE with deflation
        # Create deflation cost function
        eval_count = [0]

        def cost_func(params_input):
            # Bind parameters to ansatz
            bound_circuit = ans.assign_parameters(params_input)

            # Compute energy
            job = estimator.run([(bound_circuit, H_spin)])
            energy_val = np.real(job.result()[0].data.evs)

            # Add deflation penalty for all previous states
            penalty = 0.0
            for prev_result in prev_results:
                prev_circuit = prev_result['circuit']
                job = fidelity.run(bound_circuit, prev_circuit)
                overlap = job.result().fidelities[0]
                # Use squared overlap to make penalty stronger when overlap is high
                penalty += beta * (overlap ** 2)

            total_cost = energy_val + penalty

            # Track and print progress
            eval_count[0] += 1
            iteration_count[0] = eval_count[0]
            last_energy[0] = energy_val
            if eval_count[0] % 50 == 0 or eval_count[0] == 1:
                print(f"        [Seed {seed}] Iter {eval_count[0]:4d}: E = {energy_val:.6f} (cost = {total_cost:.6f})", flush=True)

            return total_cost

        # Use scipy optimizer
        from scipy.optimize import minimize

        # Initialize parameters
        if initial_point is None:
            initial_point = np.random.random(ans.num_parameters) * 2 * np.pi

        # Optimize
        result_scipy = minimize(cost_func, initial_point, method='SLSQP',
                               options={'maxiter': maxiter})

        # Get final energy (without penalty)
        bound_circuit = ans.assign_parameters(result_scipy.x)
        job = estimator.run([(bound_circuit, H_spin)])
        energy = float(np.real(job.result()[0].data.evs))
        params = result_scipy.x

    print(f"        [Seed {seed}] Completed: {iteration_count[0]} iterations, Final E = {energy:.8f}", flush=True)

    return {
        'energy': energy,
        'params': params,
        'seed': seed,
        'level': level,
        'iterations': iteration_count[0]
    }

def compare_ed_vqd(lattice_size='L=1', J1=1.0, J2=0.3, reps=10, maxiter=5000, save_results=True, results_dir=None,
                   num_seeds=4, num_processes=None):
    """
    ED와 VQD 결과를 비교합니다 (L=1, L=2, L=4 지원).
    각 level에서 여러 initial seed로 병렬 실행하여 가장 낮은 에너지를 선택합니다.

    Parameters:
    -----------
    lattice_size : str
        Lattice size ('L=1', 'L=2', or 'L=4')
    J1 : float
        Nearest-neighbor coupling
    J2 : float
        Next-nearest-neighbor coupling
    reps : int
        VQD ansatz depth
    maxiter : int
        Maximum iterations for VQD optimizer
    save_results : bool
        Whether to save results to file
    results_dir : str, optional
        Directory to save results (default: ./results)
    num_seeds : int
        Number of different random seeds to try per level (default: 4)
    num_processes : int, optional
        Number of parallel processes (default: number of CPU cores)
    """
    # Create results directory with timestamp subdirectory
    if save_results:
        if results_dir is None:
            base_dir = os.path.join(os.path.dirname(__file__), 'results')
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_dir = os.path.join(base_dir, f"ed_vqd_{lattice_size.replace('=', '')}_{timestamp}")
        os.makedirs(results_dir, exist_ok=True)
        save_path_pkl = os.path.join(results_dir, "comparison.pkl")
        save_path_csv = os.path.join(results_dir, "comparison.csv")
        save_path_txt = os.path.join(results_dir, "comparison.txt")
    print("="*70)
    print(f"ED vs VQD Comparison for {lattice_size} Lattice")
    print(f"Parameters: J1={J1}, J2={J2}, reps={reps}, maxiter={maxiter}")
    print("="*70)

    # ========== 1. Hamiltonian 생성 ==========
    print("\n[1] Building Hamiltonian...")
    pos, edges, mixer_layers, pairs = get_lattice_config(lattice_size)
    H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    print(f"    Lattice: {lattice_size}")
    print(f"    Number of qubits: {H_spin.num_qubits}")
    print(f"    Number of Pauli terms: {len(H_spin)}")

    # ========== 2. ED 실행 ==========
    print("\n[2] Running Exact Diagonalization (ED)...")
    ed_results = ED_energy(H_spin)
    E0_ED = ed_results['energies'][0]
    E1_ED = ed_results['energies'][1]
    E2_ED = ed_results['energies'][2]

    print(f"    E0 (ED) = {E0_ED:.8f}")
    print(f"    E1 (ED) = {E1_ED:.8f}")
    print(f"    E2 (ED) = {E2_ED:.8f}")
    print(f"    Gap (E1-E0) = {E1_ED - E0_ED:.8f}")

    # ========== 3. VQD 실행 (Multi-seed parallel optimization) ==========
    print("\n[3] Running VQD with multi-seed parallel optimization...")
    print(f"    Using {num_seeds} seeds per level, {num_processes or cpu_count()} parallel processes")

    nn_edges = edges
    nnn_edges, _ = find_NNN_pairs(edges)

    # Build parametric ansatz (shared by all levels)
    ans_parametric, _ = build_ansatz(
        p_layers=reps,
        n=len(pos),
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs,
        return_init=True,
        initialization=False  # We'll add initialization separately per level
    )

    # Level-by-level optimization with multi-seed parallel runs
    k_levels = 3
    vqd_energies = []
    vqd_params = []
    prev_results = []  # Store previous level results for deflation

    print(f"    Optimizing {k_levels} energy levels sequentially...")

    for level in range(k_levels):
        # Build ansatz for this level
        # Level 0 (E0): WITH initialization
        # Level 1+ (E1, E2, ...): WITHOUT initialization
        if level == 0:
            print(f"\n    Level {level} (Ground State): Using singlet initialization")
            _, init_circuit = build_ansatz(
                p_layers=reps,
                n=len(pos),
                nn_edges=nn_edges,
                nnn_edges=nnn_edges,
                mixer_layers=mixer_layers,
                pairs=pairs,
                return_init=True,
                initialization=True  # Include singlet initialization for E0
            )
            ans = init_circuit.compose(ans_parametric)
            best_initial_point = np.random.normal(0.0, 0.03/max(1, reps), ans.num_parameters)
        else:
            print(f"\n    Level {level} (Excited State): No initialization")
            ans = ans_parametric  # No initialization for excited states
            # For excited states, use previous best params as starting point (with perturbation)
            if level > 0 and len(vqd_params) > 0:
                # Start from previous level's parameters with small perturbation
                perturbation = np.random.normal(0, 0.1, len(vqd_params[-1]))
                best_initial_point = vqd_params[-1] + perturbation
            else:
                best_initial_point = np.random.normal(0.0, 0.03/max(1, reps), ans.num_parameters)
        print(f"\n    Level {level}: Running {num_seeds} parallel optimizations...")
        print(f"    " + "="*66)

        # Generate seeds for this level
        base_seed = 1000 * (level + 1)
        seeds = [base_seed + i for i in range(num_seeds)]

        # Run parallel optimizations with different seeds
        # Use adaptive beta: stronger for higher levels to ensure proper deflation
        # Beta needs to be >> energy gap to prevent collapse to lower states
        adaptive_beta = 50.0 * (2 ** level)  # 50, 100, 200 for levels 0, 1, 2

        run_func = partial(run_vqd_single_level,
                          level=level,
                          H_spin=H_spin,
                          ans=ans,
                          maxiter=maxiter,
                          prev_results=prev_results,
                          beta=adaptive_beta,
                          initial_point=best_initial_point)

        if num_processes == 1:
            # Sequential execution for debugging
            results = [run_func(seed) for seed in seeds]
        else:
            # Parallel execution using 'spawn' context to avoid deadlock
            ctx = get_context('spawn')
            with ctx.Pool(processes=num_processes) as pool:
                results = pool.map(run_func, seeds)

        print(f"    " + "="*66)

        # Find the best result (lowest energy)
        best_result = min(results, key=lambda x: x['energy'])
        best_energy = best_result['energy']
        best_params = best_result['params']
        best_seed = best_result['seed']

        # Print summary of all results
        print(f"\n    Summary for Level {level} (beta={adaptive_beta}):")
        for r in sorted(results, key=lambda x: x['energy']):
            marker = "★" if r['seed'] == best_seed else " "
            print(f"      {marker} Seed {r['seed']}: E = {r['energy']:.8f} ({r['iterations']} iters)")

        print(f"\n      ✓ Best: E = {best_energy:.8f} (seed={best_seed})")
        print(f"      Range: [{min(r['energy'] for r in results):.8f}, {max(r['energy'] for r in results):.8f}]")
        print(f"      Spread: {max(r['energy'] for r in results) - min(r['energy'] for r in results):.8f}")

        # Store results
        vqd_energies.append(best_energy)
        vqd_params.append(best_params)

        # Create circuit for this level and add to prev_results for next level's deflation
        best_circuit = ans.assign_parameters(best_params)
        prev_results.append({
            'params': best_params,
            'circuit': best_circuit,
            'energy': best_energy
        })

    E0_VQD = vqd_energies[0]
    E1_VQD = vqd_energies[1]
    E2_VQD = vqd_energies[2]
    
    print(f"    E0 (VQD) = {E0_VQD:.8f}")
    print(f"    E1 (VQD) = {E1_VQD:.8f}")
    print(f"    E2 (VQD) = {E2_VQD:.8f}")
    print(f"    Gap (E1-E0) = {E1_VQD - E0_VQD:.8f}")
    
    # ========== 4. 비교 결과 ==========
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    diff_E0 = abs(E0_ED - E0_VQD)
    diff_E1 = abs(E1_ED - E1_VQD)
    diff_E2 = abs(E2_ED - E2_VQD)
    
    print(f"\nEnergy Level 0 (Ground State):")
    print(f"  ED:  {E0_ED:.8f}")
    print(f"  VQD: {E0_VQD:.8f}")
    print(f"  |Difference|: {diff_E0:.8f}")
    print(f"  Relative error: {diff_E0/abs(E0_ED)*100:.4f}%")
    
    print(f"\nEnergy Level 1 (1st Excited):")
    print(f"  ED:  {E1_ED:.8f}")
    print(f"  VQD: {E1_VQD:.8f}")
    print(f"  |Difference|: {diff_E1:.8f}")
    print(f"  Relative error: {diff_E1/abs(E1_ED)*100:.4f}%")
    
    print(f"\nEnergy Level 2 (2nd Excited):")
    print(f"  ED:  {E2_ED:.8f}")
    print(f"  VQD: {E2_VQD:.8f}")
    print(f"  |Difference|: {diff_E2:.8f}")
    print(f"  Relative error: {diff_E2/abs(E2_ED)*100:.4f}%")
    
    # ========== 5. 판정 ==========
    print("\n" + "="*70)
    print("VERDICT")
    print("="*70)
    
    tolerance = 1e-3  # 0.1% tolerance
    
    if diff_E0 < tolerance and diff_E1 < tolerance and diff_E2 < tolerance:
        print("✅ PASS: VQD results match ED within tolerance!")
    else:
        print("❌ FAIL: VQD results differ from ED significantly.")
        if diff_E0 >= tolerance:
            print(f"   - E0 difference ({diff_E0:.6f}) exceeds tolerance ({tolerance})")
        if diff_E1 >= tolerance:
            print(f"   - E1 difference ({diff_E1:.6f}) exceeds tolerance ({tolerance})")
        if diff_E2 >= tolerance:
            print(f"   - E2 difference ({diff_E2:.6f}) exceeds tolerance ({tolerance})")
    
    print("="*70)

    # Prepare results dictionary
    results = {
        'parameters': {
            'lattice': lattice_size,
            'J1': J1,
            'J2': J2,
            'reps': reps,
            'maxiter': maxiter,
            'num_seeds': num_seeds,
            'num_processes': num_processes or cpu_count()
        },
        'ED': {'E0': E0_ED, 'E1': E1_ED, 'E2': E2_ED},
        'VQD': {
            'E0': E0_VQD,
            'E1': E1_VQD,
            'E2': E2_VQD,
            'eigenvalues': vqd_energies,
            'optimal_parameters': vqd_params,
        },
        'diff': {'E0': diff_E0, 'E1': diff_E1, 'E2': diff_E2},
        'pass': diff_E0 < tolerance and diff_E1 < tolerance and diff_E2 < tolerance,
    }

    # Save results
    if save_results:
        # Save as pickle
        with open(save_path_pkl, 'wb') as f:
            pickle.dump(results, f)

        # Save as CSV
        with open(save_path_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Parameter', 'Value'])
            writer.writerow(['Lattice', lattice_size])
            writer.writerow(['J1', J1])
            writer.writerow(['J2', J2])
            writer.writerow(['reps', reps])
            writer.writerow(['maxiter', maxiter])
            writer.writerow([])
            writer.writerow(['Energy Level', 'ED', 'VQD', 'Difference', 'Relative Error (%)'])
            writer.writerow(['E0 (Ground)', f'{E0_ED:.8f}', f'{E0_VQD:.8f}', f'{diff_E0:.8f}', f'{diff_E0/abs(E0_ED)*100:.4f}'])
            writer.writerow(['E1 (1st Excited)', f'{E1_ED:.8f}', f'{E1_VQD:.8f}', f'{diff_E1:.8f}', f'{diff_E1/abs(E1_ED)*100:.4f}'])
            writer.writerow(['E2 (2nd Excited)', f'{E2_ED:.8f}', f'{E2_VQD:.8f}', f'{diff_E2:.8f}', f'{diff_E2/abs(E2_ED)*100:.4f}'])
            writer.writerow([])
            writer.writerow(['Pass/Fail', 'PASS' if results['pass'] else 'FAIL'])

        # Save as TXT (human-readable)
        with open(save_path_txt, 'w') as f:
            f.write("="*70 + "\n")
            f.write("ED vs VQD Comparison Results\n")
            f.write("="*70 + "\n\n")
            f.write(f"Parameters:\n")
            f.write(f"  Lattice = {lattice_size}\n")
            f.write(f"  J1 = {J1}\n")
            f.write(f"  J2 = {J2}\n")
            f.write(f"  reps = {reps}\n")
            f.write(f"  maxiter = {maxiter}\n\n")
            f.write("="*70 + "\n")
            f.write("Energy Comparison\n")
            f.write("="*70 + "\n\n")
            f.write(f"Ground State (E0):\n")
            f.write(f"  ED:  {E0_ED:.8f}\n")
            f.write(f"  VQD: {E0_VQD:.8f}\n")
            f.write(f"  Difference: {diff_E0:.8f}\n")
            f.write(f"  Relative Error: {diff_E0/abs(E0_ED)*100:.4f}%\n\n")
            f.write(f"1st Excited State (E1):\n")
            f.write(f"  ED:  {E1_ED:.8f}\n")
            f.write(f"  VQD: {E1_VQD:.8f}\n")
            f.write(f"  Difference: {diff_E1:.8f}\n")
            f.write(f"  Relative Error: {diff_E1/abs(E1_ED)*100:.4f}%\n\n")
            f.write(f"2nd Excited State (E2):\n")
            f.write(f"  ED:  {E2_ED:.8f}\n")
            f.write(f"  VQD: {E2_VQD:.8f}\n")
            f.write(f"  Difference: {diff_E2:.8f}\n")
            f.write(f"  Relative Error: {diff_E2/abs(E2_ED)*100:.4f}%\n\n")
            f.write("="*70 + "\n")
            f.write(f"Verdict: {'PASS' if results['pass'] else 'FAIL'}\n")
            f.write("="*70 + "\n")

        print(f"\n✅ Results saved:")
        print(f"   - Pickle: {save_path_pkl}")
        print(f"   - CSV:    {save_path_csv}")
        print(f"   - TXT:    {save_path_txt}")

    return results, (save_path_pkl, save_path_csv, save_path_txt) if save_results else None


# Backward compatibility functions
def compare_ed_vqd_L1(J1=1.0, J2=0.3, reps=10, maxiter=5000, save_results=True, results_dir=None, num_seeds=4, num_processes=None):
    """Backward compatibility wrapper for L=1 lattice."""
    return compare_ed_vqd('L=1', J1=J1, J2=J2, reps=reps, maxiter=maxiter, save_results=save_results,
                         results_dir=results_dir, num_seeds=num_seeds, num_processes=num_processes)

def compare_ed_vqd_L2(J1=1.0, J2=0.3, reps=10, maxiter=5000, save_results=True, results_dir=None, num_seeds=4, num_processes=None):
    """Compare ED and VQD for L=2 lattice."""
    return compare_ed_vqd('L=2', J1=J1, J2=J2, reps=reps, maxiter=maxiter, save_results=save_results,
                         results_dir=results_dir, num_seeds=num_seeds, num_processes=num_processes)

def compare_ed_vqd_L4(J1=1.0, J2=0.3, reps=10, maxiter=5000, save_results=True, results_dir=None, num_seeds=4, num_processes=None):
    """Compare ED and VQD for L=4 lattice."""
    return compare_ed_vqd('L=4', J1=J1, J2=J2, reps=reps, maxiter=maxiter, save_results=save_results,
                         results_dir=results_dir, num_seeds=num_seeds, num_processes=num_processes)


if __name__ == "__main__":
    import sys

    # Parse command line arguments
    if len(sys.argv) > 1:
        lattice_size = sys.argv[1]
        if lattice_size not in ['L=1', 'L=2', 'L=4']:
            print(f"Error: Invalid lattice size '{lattice_size}'. Must be 'L=1', 'L=2', or 'L=4'")
            sys.exit(1)
    else:
        lattice_size = 'L=1'  # Default

    # Get optional parameters
    J1 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
    reps = int(sys.argv[4]) if len(sys.argv) > 4 else 10
    maxiter = int(sys.argv[5]) if len(sys.argv) > 5 else 5000
    num_seeds = int(sys.argv[6]) if len(sys.argv) > 6 else 4
    num_processes = int(sys.argv[7]) if len(sys.argv) > 7 else None

    print(f"\n{'='*70}")
    print(f"Running ED vs VQD comparison for {lattice_size}")
    print(f"Parameters: J1={J1}, J2={J2}, reps={reps}, maxiter={maxiter}")
    print(f"Multi-seed: {num_seeds} seeds, {num_processes or cpu_count()} processes")
    print(f"{'='*70}\n")

    # Run comparison
    results, save_paths = compare_ed_vqd(lattice_size, J1=J1, J2=J2, reps=reps, maxiter=maxiter,
                                        save_results=True, num_seeds=num_seeds, num_processes=num_processes)

    if save_paths:
        print(f"\n📁 Results saved to:")
        print(f"   - {save_paths[0]}")
        print(f"   - {save_paths[1]}")
        print(f"   - {save_paths[2]}")

