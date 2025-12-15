"""
ED vs VQD 검증 스크립트 (최종 수정본)
- k_levels 옵션 추가 (계산할 레벨 수 지정)
- output_name 옵션 추가 (저장 파일명 지정)
- L=1, L=2 특정 파라미터(J1=1.0, J2=0.3)일 때 하드코딩된 ED 값 사용
"""

try:
    from kmh_lieb_module.kmh_j1j2_lieb_minimal import *
except ModuleNotFoundError:
    try:
        from kmh_j1j2_lieb_minimal import *
    except ImportError:
        print("Error: 'kmh_j1j2_lieb_minimal' module not found.")
        # 가상 환경이나 경로 문제일 수 있으니 확인 필요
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
import sys
import argparse 

# ==============================================================================
# 1. Helper Functions (Lattice & Worker)
# ==============================================================================

def get_lattice_config(lattice_size):
    """
    Get lattice configuration for different sizes.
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
        mixer_layers = []#[[(0,1), (2,3), (8,9), (10,11)],
                    # [(1,2), (3,4), (9,10), (11,12)],
                    # [(0,5), (2,6), (4,7)],
                    # [(5,8), (6,10), (7,12)]]
        pairs = custom_vbs_pairing('L=2')

    elif lattice_size == 'L=4':
        pos, edges = pos4, E4
        mixer_layers = [[(0,1), (2,3), (8,9), (10,11), (16,17), (18,19)],
                    [(1,2), (3,4), (9,10), (11,12), (17,18), (19,20)],
                    [(0,5), (2,6), (4,7), (8,13), (10,14), (12,15)],
                    [(5,8), (6,10), (7,12), (13,16), (14,18), (15,20)]]
        pairs = custom_vbs_pairing('L=4')

    else:
        raise ValueError(f"Unknown lattice size: {lattice_size}. Must be 'L=1', 'L=2', or 'L=4'")

    return pos, edges, mixer_layers, pairs


def run_vqd_single_level(seed, level, H_spin, ans, maxiter, prev_results, beta=50.0,
                         use_initialization=True, reps=10):
    """
    Run VQD for a single level with a single seed.
    """
    import os
    from qiskit_algorithms.optimizers import SLSQP
    from qiskit_algorithms.minimum_eigensolvers import VQE
    from qiskit.primitives import StatevectorEstimator, StatevectorSampler
    from qiskit_algorithms.state_fidelities import ComputeUncompute

    # Disable Qiskit internal parallelization to prevent deadlock
    os.environ['QISKIT_IN_PARALLEL'] = 'TRUE'
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'

    np.random.seed(seed)
    estimator = StatevectorEstimator(seed=seed)
    sampler = StatevectorSampler(seed=seed)
    fidelity = ComputeUncompute(sampler)

    if use_initialization:
        # Ground state or near-ground state: small perturbation
        initial_point = np.random.normal(0.0, 0.03/max(1, reps), ans.num_parameters)
    else:
        # Higher excited states: random uniform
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

    opt = SLSQP(maxiter=maxiter)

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
    """
    ED와 VQD 결과를 비교합니다. (다중 레벨, 파일명 커스텀, 하드코딩 ED 값 지원)
    """
    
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

    # ========== 2. ED 실행 (Hardcoded값 또는 실제 계산) ==========
    print("\n[2] Running Exact Diagonalization (ED)...")
    
    ed_energies = []
    
    # J1, J2 비교를 위한 epsilon
    is_target_param = (abs(J1 - 1.0) < 1e-7) and (abs(J2 - 0.3) < 1e-7)
    
    if lattice_size == 'L=1' and is_target_param:
        print("    ℹ Using pre-calculated HARDCODED values for L=1 (J1=1.0, J2=0.3)")
        # E0_exact, E1_exact, E2_exact (k=3 기준)
        ed_energies = [-3.423068, -2.931070, -2.766391]
        
    elif lattice_size == 'L=2' and is_target_param:
        print("    ℹ Using pre-calculated HARDCODED values for L=2 (J1=1.0, J2=0.3)")
        # User provided values for L=2
        ed_energies = [-5.49025433, -5.09062418, -4.98954882]

    else:
        # 그 외의 경우 실제 계산 수행
        try:
            # compute_sz=False로 하여 속도 최적화
            print(f"    ℹ Calculating actual ED eigenvalues for {lattice_size}...")
            ed_results = ED_energy(H_spin, compute_sz=False) 
            ed_energies = ed_results['energies']
        except Exception as e:
            print(f"    ⚠ ED Calculation skipped/failed: {e}")
            ed_energies = []

    # ED 결과 출력 (동적)
    if len(ed_energies) < k_levels:
         print(f"    ⚠ Note: Available ED levels ({len(ed_energies)}) < requested ({k_levels}).")

    for i in range(min(k_levels, len(ed_energies))):
        print(f"    E{i} (ED) = {ed_energies[i]:.8f}")
    
    if len(ed_energies) >= 2:
        print(f"    Gap (E1-E0) = {ed_energies[1] - ed_energies[0]:.8f}")

    # ========== 3. VQD 실행 ==========
    print("\n[3] Running VQD with multi-seed parallel optimization...")
    print(f"    Using {num_seeds} seeds per level, {num_processes or cpu_count()} parallel processes")

    nn_edges = edges
    nnn_edges, _ = find_NNN_pairs(edges)

    # Ansatz 구성
    ans_parametric, init_circuit = build_ansatz(
        p_layers=reps,
        n=len(pos),
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs,
        return_init=True,
        initialization='singlet'
    )
    ans = init_circuit.compose(ans_parametric)

    vqd_energies = []
    vqd_params = []
    prev_results = []
    
    # E0 파일 로드 로직
    e0_loaded = False
    if load_e0_path is not None and os.path.exists(load_e0_path):
        print(f"\n    Loading pre-computed E0 from: {load_e0_path}")
        try:
            with open(load_e0_path, 'rb') as f:
                e0_data = pickle.load(f)
            # 파라미터 검증
            if (e0_data['lattice_size'] == lattice_size and
                e0_data['J1'] == J1 and e0_data['J2'] == J2 and
                e0_data['reps'] == reps):
                
                best_energy = e0_data['energy']
                best_params = e0_data['params']
                best_circuit = ans.assign_parameters(best_params)
                
                vqd_energies.append(best_energy)
                vqd_params.append(best_params)
                prev_results.append({
                    'params': best_params,
                    'circuit': best_circuit,
                    'energy': best_energy,
                    'energy_history': e0_data.get('energy_history', []),
                    'all_seed_results': e0_data.get('all_seed_results', [])
                })
                e0_loaded = True
                print(f"    ✓ E0 loaded successfully: E = {best_energy:.8f}")
            else:
                print(f"    ⚠ Parameter mismatch in loaded E0. Recomputing.")
        except Exception as e:
            print(f"    ⚠ Failed to load E0: {e}")

    print(f"    Optimizing {k_levels} energy levels sequentially...")

    start_level = 1 if e0_loaded else 0

    # VQD Main Loop
    for level in range(start_level, k_levels):
        if level == 0:
            print(f"\n    Level {level} (Ground State): Singlet initialization + small perturbation")
            use_init = True
            adaptive_beta = 0.0
        else:
            print(f"\n    Level {level} (Excited State): Singlet initialization + random parameters")
            use_init = False
            adaptive_beta = 50.0

        print(f"\n    Level {level}: Running {num_seeds} parallel optimizations...")
        print(f"    " + "="*66)

        base_seed = 1000 * (level + 1)
        seeds = [base_seed + i for i in range(num_seeds)]

        run_func = partial(run_vqd_single_level,
                          level=level,
                          H_spin=H_spin,
                          ans=ans,
                          maxiter=maxiter,
                          prev_results=prev_results,
                          beta=adaptive_beta,
                          use_initialization=use_init,
                          reps=reps)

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

        vqd_energies.append(best_energy)
        vqd_params.append(best_params)

        best_circuit = ans.assign_parameters(best_params)
        prev_results.append({
            'params': best_params,
            'circuit': best_circuit,
            'energy': best_energy,
            'energy_history': best_result.get('energy_history', []),
            'all_seed_results': results
        })

        if level == 0 and save_e0_only and save_results:
             if results_dir:
                e0_save_path = os.path.join(results_dir, "e0_state.pkl")
                e0_data = {
                    'lattice_size': lattice_size, 'J1': J1, 'J2': J2,
                    'reps': reps, 'maxiter': maxiter, 'num_seeds': num_seeds,
                    'energy': best_energy, 'params': best_params, 'seed': best_seed,
                    'iterations': best_result['iterations'],
                    'energy_history': best_result.get('energy_history', []),
                    'all_seed_results': results
                }
                with open(e0_save_path, 'wb') as f:
                    pickle.dump(e0_data, f)
                print(f"\n✅ E0 state saved to: {e0_save_path}")
                return {'E0': best_energy}, e0_save_path

    # VQD 결과 요약 출력
    for i in range(len(vqd_energies)):
        print(f"    E{i} (VQD) = {vqd_energies[i]:.8f}")
    
    # ========== 4. 비교 결과 (동적 루프) ==========
    print("\n" + "="*70)
    print("COMPARISON RESULTS")
    print("="*70)
    
    diffs = {}
    pass_flag = True
    tolerance = 1e-3
    
    num_compare = min(len(ed_energies), len(vqd_energies))
    
    for i in range(num_compare):
        ed_val = ed_energies[i]
        vqd_val = vqd_energies[i]
        diff = abs(ed_val - vqd_val)
        diffs[f'E{i}'] = diff
        
        rel_error = 0.0
        if abs(ed_val) > 1e-9:
             rel_error = diff/abs(ed_val)*100
             
        print(f"\nEnergy Level {i}:")
        print(f"  ED:  {ed_val:.8f}")
        print(f"  VQD: {vqd_val:.8f}")
        print(f"  |Difference|: {diff:.8f}")
        print(f"  Relative error: {rel_error:.4f}%")
        
        if diff >= tolerance:
            pass_flag = False

    # ========== 5. 판정 ==========
    print("\n" + "="*70)
    print("VERDICT")
    print("="*70)
    
    if pass_flag:
        print("✅ PASS: VQD results match ED within tolerance!")
    else:
        print("❌ FAIL: VQD results differ from ED significantly.")
        for level_key, d in diffs.items():
            if d >= tolerance:
                 print(f"   - {level_key} difference ({d:.6f}) exceeds tolerance ({tolerance})")
    
    print("="*70)

    # 결과 딕셔너리
    results = {
        'parameters': {
            'lattice': lattice_size, 'J1': J1, 'J2': J2,
            'reps': reps, 'k_levels': k_levels, 'maxiter': maxiter,
        },
        'ED': {f'E{i}': ed_energies[i] for i in range(num_compare)},
        'VQD': {
            'energies': vqd_energies,
            'optimization_history': prev_results
        },
        'diff': diffs,
        'pass': pass_flag,
    }

    # 파일 저장
    if save_results:
        # Pickle
        with open(save_path_pkl, 'wb') as f:
            pickle.dump(results, f)

        # CSV
        with open(save_path_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Parameter', 'Value'])
            writer.writerow(['Lattice', lattice_size])
            writer.writerow(['J1', J1])
            writer.writerow(['J2', J2])
            writer.writerow(['reps', reps])
            writer.writerow(['k_levels', k_levels])
            writer.writerow([])
            writer.writerow(['Energy Level', 'ED', 'VQD', 'Difference', 'Relative Error (%)'])
            
            for i in range(num_compare):
                ed_val = ed_energies[i]
                vqd_val = vqd_energies[i]
                diff = diffs[f'E{i}']
                rel_err = (diff/abs(ed_val)*100) if abs(ed_val) > 1e-9 else 0.0
                writer.writerow([f'E{i}', f'{ed_val:.8f}', f'{vqd_val:.8f}', f'{diff:.8f}', f'{rel_err:.4f}'])
            
            writer.writerow([])
            writer.writerow(['Pass/Fail', 'PASS' if pass_flag else 'FAIL'])

        # TXT
        with open(save_path_txt, 'w') as f:
            f.write("="*70 + "\n")
            f.write("ED vs VQD Comparison Results\n")
            f.write("="*70 + "\n\n")
            f.write(f"Parameters:\n")
            f.write(f"  Lattice = {lattice_size}, k_levels = {k_levels}\n")
            f.write("="*70 + "\n\n")
            
            for i in range(num_compare):
                f.write(f"Level {i}:\n")
                f.write(f"  ED:  {ed_energies[i]:.8f}\n")
                f.write(f"  VQD: {vqd_energies[i]:.8f}\n")
                f.write(f"  Diff: {diffs[f'E{i}']:.8f}\n\n")
            
            f.write("="*70 + "\n")
            f.write(f"Verdict: {'PASS' if pass_flag else 'FAIL'}\n")

        print(f"\n✅ Results saved to directory: {results_dir}")

    return results, (save_path_pkl, save_path_csv, save_path_txt) if save_results else None


# ==============================================================================
# 3. Argument Parsing
# ==============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Run ED vs VQD Comparison')
    parser.add_argument('lattice', type=str, nargs='?', default='L=1', help='Lattice size (L=1, L=2, L=4)')
    parser.add_argument('--J1', type=float, default=1.0, help='J1 coupling')
    parser.add_argument('--J2', type=float, default=0.3, help='J2 coupling')
    parser.add_argument('--reps', type=int, default=10, help='Ansatz depth')
    parser.add_argument('--maxiter', type=int, default=5000, help='Optimizer max iterations')
    parser.add_argument('--seeds', type=int, default=4, help='Number of seeds per level')
    
    # 추가된 옵션들
    parser.add_argument('--k', type=int, default=3, help='Number of energy levels to compute')
    parser.add_argument('--name', type=str, default=None, help='Custom filename/directory prefix')
    
    parser.add_argument('--load-e0', type=str, default=None, help='Path to E0 pkl file')
    parser.add_argument('--save-e0-only', action='store_true', help='Compute only E0 and exit')

    args = parser.parse_args()

    print(f"\n{'='*70}")
    print(f"Running ED vs VQD comparison for {args.lattice}")
    print(f"Parameters: J1={args.J1}, J2={args.J2}, reps={args.reps}, k={args.k}")
    if args.name:
        print(f"Output Name: {args.name}")
    print(f"{'='*70}\n")

    results, save_paths = compare_ed_vqd(
        args.lattice, 
        J1=args.J1, 
        J2=args.J2, 
        reps=args.reps, 
        maxiter=args.maxiter,
        num_seeds=args.seeds,
        k_levels=args.k,
        output_name=args.name,
        load_e0_path=args.load_e0,
        save_e0_only=args.save_e0_only
    )