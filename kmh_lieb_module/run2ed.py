"""
ED vs VQD 검증 스크립트 (Degeneracy 고려 Infidelity 계산 추가)
"""

try:
    from kmh_lieb_module.kmh_j1j2_lieb_minimal import *
except ModuleNotFoundError:
    try:
        from kmh_j1j2_lieb_minimal import *
    except ImportError:
        print("Error: 'kmh_j1j2_lieb_minimal' module not found.")
        import sys
        sys.exit(1)

import numpy as np
import pickle
import os
import csv
from datetime import datetime
from multiprocessing import cpu_count, get_context
from functools import partial
from qiskit_algorithms.optimizers import SLSQP
from qiskit.quantum_info import Statevector
import sys
import argparse 

# ==============================================================================
# 1. Helper Functions (Lattice & Worker)
# ==============================================================================

def get_lattice_config(lattice_size):
    """Get lattice configuration."""
    if lattice_size == 'L=1':
        pos, edges = pos1, E1
        mixer_layers = [[(0,1), (5,6)], [(0,3), (2,4)], [(1,2), (6,7)], [(3,5), (4,7)]]
        pairs = custom_vbs_pairing('L=1')
    elif lattice_size == 'L=2':
        pos, edges = pos2, E2
        mixer_layers = None#[[(0,1), (2,3), (8,9), (10,11)], [(1,2), (3,4), (9,10), (11,12)],
                    #[(0,5), (2,6), (4,7)], [(5,8), (6,10), (7,12)]]
        pairs = custom_vbs_pairing('L=2')
    elif lattice_size == 'L=4':
        pos, edges = pos4, E4
        mixer_layers = [[(0,1), (2,3), (8,9), (10,11), (16,17), (18,19)],
                    [(1,2), (3,4), (9,10), (11,12), (17,18), (19,20)],
                    [(0,5), (2,6), (4,7), (8,13), (10,14), (12,15)],
                    [(5,8), (6,10), (7,12), (13,16), (14,18), (15,20)]]
        pairs = custom_vbs_pairing('L=4')
    else:
        raise ValueError(f"Unknown lattice size: {lattice_size}")
    return pos, edges, mixer_layers, pairs

def get_ed_eigenstates_with_subspaces(H_spin, k_levels=3, tol=1e-6):
    """
    [NEW] Calculate exact eigenstates and handle degeneracy correctly.
    Returns energies and a mapping of level index to its corresponding subspace (list of vectors).
    """
    print("    ⏳ Calculating Exact Eigenstates & Analyzing Degeneracy...")
    H_matrix = H_spin.to_matrix()
    vals, vecs = np.linalg.eigh(H_matrix)
    
    # Extract only up to needed levels (plus some buffer to check degeneracy boundary)
    # But for full subspace analysis, better to keep close ones.
    
    ed_energies = vals[:k_levels]
    ed_subspaces = {}
    
    # Degeneracy grouping logic
    # VQD Level k should be compared against the subspace of ED Eigenvalues approx equal to vals[k]
    for i in range(k_levels):
        target_energy = vals[i]
        
        # Find all indices j where |vals[j] - vals[i]| < tol
        # This identifies the full degenerate subspace this level belongs to
        degenerate_indices = np.where(np.abs(vals - target_energy) < tol)[0]
        
        # Collect corresponding statevectors
        subspace_vectors = []
        for idx in degenerate_indices:
            subspace_vectors.append(Statevector(vecs[:, idx]))
            
        ed_subspaces[i] = subspace_vectors
        
        # Debug info for degeneracy
        if len(degenerate_indices) > 1 and i == degenerate_indices[0]: # Print once per group
            print(f"      ℹ Degeneracy detected at E ~ {target_energy:.4f}: {len(degenerate_indices)} states")
            
    return ed_energies, ed_subspaces

def run_vqd_single_level(seed, level, H_spin, ans, maxiter, prev_results, beta=100.0,
                         use_initialization=True, reps=10):
    """Run VQD for a single level with a single seed."""
    import os
    from qiskit_algorithms.optimizers import SLSQP
    from qiskit_algorithms.minimum_eigensolvers import VQE
    from qiskit.primitives import StatevectorEstimator, StatevectorSampler
    from qiskit_algorithms.state_fidelities import ComputeUncompute

    os.environ['QISKIT_IN_PARALLEL'] = 'TRUE'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    np.random.seed(seed)
    estimator = StatevectorEstimator(seed=seed)
    sampler = StatevectorSampler(seed=seed)
    fidelity = ComputeUncompute(sampler)

    if use_initialization:
        initial_point = np.random.normal(0.0, 0.03/max(1, reps), ans.num_parameters)
    else:
        initial_point = np.random.uniform(-np.pi, np.pi, ans.num_parameters)

    iteration_count = [0]
    last_energy = [None]
    energy_history = []

    def vqe_callback(eval_count, params, value, meta):
        iteration_count[0] = eval_count
        last_energy[0] = value
        energy_history.append({'iteration': eval_count, 'energy': value})
        if eval_count % 50 == 0 or eval_count == 1:
            print(f"        [Seed {seed}] Iter {eval_count:4d}: E = {value:.6f}", flush=True)

    opt = SLSQP(
    maxiter=maxiter, 
    tol=1e-3,       # 전체 허용 오차
    ftol=1e-3       # 함수 값 변화 허용 오차 (이게 핵심)
    )
    if level == 0:
        vqe = VQE(estimator, ans, opt, initial_point=initial_point, callback=vqe_callback)
        result = vqe.compute_minimum_eigenvalue(operator=H_spin)
        energy = float(np.real(result.eigenvalue))
        params = result.optimal_point
    else:
        eval_count = [0]
        def cost_func(params_input):
            bound_circuit = ans.assign_parameters(params_input)
            job = estimator.run([(bound_circuit, H_spin)])
            energy_val = np.real(job.result()[0].data.evs)

            penalty = 0.0
            overlaps_list = []
            for prev_result in prev_results:
                prev_circuit = prev_result['circuit']
                job = fidelity.run(bound_circuit, prev_circuit)
                overlap = job.result().fidelities[0]
                overlaps_list.append(overlap)
                penalty += beta * overlap

            total_cost = energy_val + penalty
            eval_count[0] += 1
            iteration_count[0] = eval_count[0]
            last_energy[0] = energy_val
            energy_history.append({'iteration': eval_count[0], 'energy': energy_val, 'penalty': penalty, 'cost': total_cost})
            
            if eval_count[0] % 50 == 0 or eval_count[0] == 1:
                overlaps_str = ", ".join([f"{o:.4f}" for o in overlaps_list])
                print(f"        [Seed {seed}] Iter {eval_count[0]:4d}: E = {energy_val:.6f}, penalty = {penalty:.6f}, overlaps = [{overlaps_str}], cost = {total_cost:.6f}", flush=True)

            return total_cost

        from scipy.optimize import minimize
        result_scipy = minimize(cost_func, initial_point, method='SLSQP',
                               options={'maxiter': maxiter, 'rhobeg': 0.5})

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
        'iterations': iteration_count[0],
        'energy_history': energy_history
    }

# ==============================================================================
# 2. Main Comparison Function
# ==============================================================================

def compare_ed_vqd(lattice_size='L=1', J1=1.0, J2=0.3, reps=10, maxiter=5000, 
                   save_results=True, results_dir=None, num_seeds=4, num_processes=None, 
                   load_e0_path=None, save_e0_only=False,
                   k_levels=3, output_name=None):
    
    # --- 저장 경로 설정 ---
    if save_results:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        if results_dir is None:
            base_dir = os.path.join(os.path.dirname(__file__), 'results')
            if output_name:
                dir_name = f"{output_name}_{lattice_size.replace('=', '')}"
            else:
                dir_name = f"ed_vqd_{lattice_size.replace('=', '')}_{timestamp}"
            results_dir = os.path.join(base_dir, dir_name)
            
        os.makedirs(results_dir, exist_ok=True)
        base_filename = output_name if output_name else "comparison"
        save_path_pkl = os.path.join(results_dir, f"{base_filename}.pkl")
        save_path_csv = os.path.join(results_dir, f"{base_filename}.csv")
        save_path_txt = os.path.join(results_dir, f"{base_filename}.txt")

    print("="*70)
    print(f"ED vs VQD Comparison for {lattice_size}")
    print(f"Parameters: J1={J1}, J2={J2}, reps={reps}, maxiter={maxiter}")
    print(f"Target Levels: k={k_levels}")
    print("="*70)

    # ========== 1. Hamiltonian 생성 ==========
    print("\n[1] Building Hamiltonian...")
    pos, edges, mixer_layers, pairs = get_lattice_config(lattice_size)
    H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    print(f"    Lattice: {lattice_size}")
    print(f"    Number of qubits: {H_spin.num_qubits}")
    print(f"    Number of Pauli terms: {len(H_spin)}")

    # ========== 2. ED 실행 (Infidelity 계산을 위해 항상 Eigenvector 계산) ==========
    print("\n[2] Running Exact Diagonalization (ED)...")
    
    # [수정] Infidelity 계산을 위해 이제는 반드시 대각화를 수행하여 Subspace 정보를 얻습니다.
    # L=1, L=2는 계산량이 적으므로 하드코딩보다 정확성을 우선시합니다.
    try:
        ed_energies, ed_subspaces = get_ed_eigenstates_with_subspaces(H_spin, k_levels=k_levels)
    except Exception as e:
        print(f"    ⚠ ED Calculation failed: {e}")
        return None, None

    # ED 결과 출력
    if len(ed_energies) < k_levels:
         print(f"    ⚠ Note: Available ED levels ({len(ed_energies)}) < requested ({k_levels}).")
    for i in range(min(k_levels, len(ed_energies))):
        print(f"    E{i} (ED) = {ed_energies[i]:.8f}")
    if len(ed_energies) >= 2:
        print(f"    Gap (E1-E0) = {ed_energies[1] - ed_energies[0]:.8f}")

    # ========== 3. VQD 실행 ==========
    print("\n[3] Running VQD with multi-seed parallel optimization...")
    nn_edges = edges
    nnn_edges, _ = find_NNN_pairs(edges)

    ans_parametric, init_circuit = build_ansatz(
        p_layers=reps, n=len(pos), nn_edges=nn_edges, nnn_edges=nnn_edges,
        mixer_layers=mixer_layers, pairs=pairs, return_init=True, initialization='singlet'
    )
    ans = init_circuit.compose(ans_parametric)

    vqd_energies = []
    vqd_params = []
    vqd_statevectors = []
    vqd_infidelities = [] # [NEW] Infidelity 저장
    prev_results = []
    
    # E0 로드 로직 (생략 - 필요시 이전 코드 참고, Infidelity 계산을 위해 재검증 필요하므로 로드 시에도 계산 수행 추천)
    start_level = 0
    
    # VQD Loop
    for level in range(start_level, k_levels):
        if level == 0:
            print(f"\n    Level {level} (Ground State): Singlet initialization + small perturbation")
            use_init, adaptive_beta = True, 0.0
        else:
            print(f"\n    Level {level} (Excited State): Singlet initialization + random parameters")
            use_init, adaptive_beta = False, 100.0

        print(f"\n    Level {level}: Running {num_seeds} parallel optimizations...")
        print(f"    " + "="*66)

        base_seed = 1000 * (level + 1)
        seeds = [base_seed + i for i in range(num_seeds)]
        run_func = partial(run_vqd_single_level, level=level, H_spin=H_spin, ans=ans,
                          maxiter=maxiter, prev_results=prev_results, beta=adaptive_beta,
                          use_initialization=use_init, reps=reps)

        if num_processes == 1:
            results = [run_func(seed) for seed in seeds]
        else:
            ctx = get_context('spawn')
            with ctx.Pool(processes=num_processes) as pool:
                results = pool.map(run_func, seeds)

        print(f"    " + "="*66)
        best_result = min(results, key=lambda x: x['energy'])
        best_energy = best_result['energy']
        best_params = best_result['params']
        best_seed = best_result['seed']

        print(f"\n    Summary for Level {level} (beta={adaptive_beta}):")
        for r in sorted(results, key=lambda x: x['energy']):
            marker = "★" if r['seed'] == best_seed else " "
            print(f"      {marker} Seed {r['seed']}: E = {r['energy']:.8f} ({r['iterations']} iters)")
        print(f"\n      ✓ Best: E = {best_energy:.8f} (seed={best_seed})")

        # [NEW] Infidelity Calculation (Subspace Fidelity)
        # 1. Statevector 생성
        best_circuit = ans.assign_parameters(best_params)
        best_sv = Statevector(best_circuit)
        vqd_statevectors.append(best_sv)
        
        # 2. Subspace Fidelity 계산
        # VQD가 찾은 상태가 해당 에너지 레벨의 "어떤" 축퇴 상태와 겹치는지 확인
        target_subspace = ed_subspaces[level] # 해당 레벨의 축퇴 벡터 리스트
        
        subspace_fidelity = 0.0
        for exact_sv in target_subspace:
            overlap = abs(best_sv.inner(exact_sv))**2
            subspace_fidelity += overlap # 축퇴 공간 내 모든 기저와의 overlap 합
            
        infidelity = 1.0 - subspace_fidelity
        # 수치적 오차로 인해 약간 0보다 작아질 수 있음
        if infidelity < 0 and infidelity > -1e-9: infidelity = 0.0
        
        vqd_infidelities.append(infidelity)
        print(f"      🔍 Infidelity (Degeneracy Corrected): {infidelity:.8e}")

        # 저장
        vqd_energies.append(best_energy)
        vqd_params.append(best_params)
        
        prev_results.append({
            'params': best_params, 'circuit': best_circuit, 'energy': best_energy,
            'energy_history': best_result.get('energy_history', []),
            'all_seed_results': results
        })

    # 결과 출력 및 저장
    for i in range(len(vqd_energies)):
        print(f"    E{i} (VQD) = {vqd_energies[i]:.8f}, Infidelity = {vqd_infidelities[i]:.8e}")
    
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    diffs = {}
    pass_flag = True
    tolerance = 1e-6
    num_compare = min(len(ed_energies), len(vqd_energies))
    
    for i in range(num_compare):
        ed_val = ed_energies[i]
        vqd_val = vqd_energies[i]
        diff = abs(ed_val - vqd_val)
        diffs[f'E{i}'] = diff
        rel_error = (diff/abs(ed_val)*100) if abs(ed_val) > 1e-9 else 0.0
        infid = vqd_infidelities[i]
             
        print(f"\nEnergy Level {i}:")
        print(f"  ED:  {ed_val:.8f}")
        print(f"  VQD: {vqd_val:.8f}")
        print(f"  |Diff|: {diff:.8f}")
        print(f"  Infidelity: {infid:.8e}")
        
        if diff >= tolerance:
            pass_flag = False

    print("\n" + "="*70)
    print(f"VERDICT: {'PASS' if pass_flag else 'FAIL'}")
    print("="*70)

    results = {
        'parameters': {
            'lattice': lattice_size, 'J1': J1, 'J2': J2,
            'reps': reps, 'k_levels': k_levels, 'maxiter': maxiter,
        },
        'ED': {f'E{i}': ed_energies[i] for i in range(num_compare)},
        'VQD': {
            'energies': vqd_energies,
            'infidelities': vqd_infidelities, # [NEW]
            'optimal_parameters': vqd_params,
            'final_statevectors': vqd_statevectors,
            'optimization_history': prev_results
        },
        'diff': diffs,
        'pass': pass_flag,
    }

    if save_results:
        with open(save_path_pkl, 'wb') as f:
            pickle.dump(results, f)
        
        with open(save_path_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Parameter', 'Value'])
            writer.writerow(['Lattice', lattice_size])
            writer.writerow(['J1', J1])
            writer.writerow(['J2', J2])
            writer.writerow(['reps', reps])
            writer.writerow(['k_levels', k_levels])
            writer.writerow([])
            writer.writerow(['Level', 'ED', 'VQD', 'Diff', 'Rel Err(%)', 'Infidelity'])
            for i in range(num_compare):
                ed_val = ed_energies[i]
                vqd_val = vqd_energies[i]
                diff = diffs[f'E{i}']
                rel_err = (diff/abs(ed_val)*100) if abs(ed_val) > 1e-9 else 0.0
                infid = vqd_infidelities[i]
                writer.writerow([f'E{i}', f'{ed_val:.8f}', f'{vqd_val:.8f}', f'{diff:.8f}', f'{rel_err:.4f}', f'{infid:.8e}'])
            writer.writerow([])
            writer.writerow(['Pass/Fail', 'PASS' if pass_flag else 'FAIL'])

        with open(save_path_txt, 'w') as f:
            f.write(f"ED vs VQD Comparison\nParameters: Lattice={lattice_size}, k={k_levels}\n\n")
            for i in range(num_compare):
                f.write(f"Level {i}: ED={ed_energies[i]:.8f}, VQD={vqd_energies[i]:.8f}, Diff={diffs[f'E{i}']:.8f}, Infid={vqd_infidelities[i]:.8e}\n")
            f.write(f"\nVerdict: {'PASS' if pass_flag else 'FAIL'}\n")

        print(f"\n✅ Results saved to directory: {results_dir}")

    return results, (save_path_pkl, save_path_csv, save_path_txt) if save_results else None

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run ED vs VQD Comparison')
    parser.add_argument('lattice', type=str, nargs='?', default='L=1', help='Lattice size')
    parser.add_argument('--J1', type=float, default=1.0)
    parser.add_argument('--J2', type=float, default=0.3)
    parser.add_argument('--reps', type=int, default=10)
    parser.add_argument('--maxiter', type=int, default=5000)
    parser.add_argument('--seeds', type=int, default=4)
    parser.add_argument('--k', type=int, default=3)
    parser.add_argument('--name', type=str, default=None)
    parser.add_argument('--load-e0', type=str, default=None)
    parser.add_argument('--save-e0-only', action='store_true')

    args = parser.parse_args()

    print(f"\n{'='*70}\nRunning ED vs VQD comparison for {args.lattice}\nParameters: J1={args.J1}, J2={args.J2}, reps={args.reps}, k={args.k}")
    if args.name: print(f"Output Name: {args.name}")
    print(f"{'='*70}\n")

    results, save_paths = compare_ed_vqd(
        args.lattice, J1=args.J1, J2=args.J2, reps=args.reps, maxiter=args.maxiter,
        num_seeds=args.seeds, k_levels=args.k, output_name=args.name,
        load_e0_path=args.load_e0, save_e0_only=args.save_e0_only
    )