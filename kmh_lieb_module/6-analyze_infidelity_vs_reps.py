"""
Infidelity vs Reps 분석 스크립트

주어진 repsSweep 폴더에서:
1. 폴더 이름에서 J2, s 값을 추출 (예: ed_vqd_L1_J2=0.3_s=0_repsSweep)
2. ED (Exact Diagonalization)를 실행하여 exact eigenstate 계산
3. 각 reps 폴더 (예: ed_vqd_L1_J2=0.3_reps=1, reps=2, ...)에서 VQD 결과 로드
4. VQD state를 재구성하고 ED state와 fidelity 계산
5. Infidelity = 1 - F를 계산
6. CSV 파일 출력: reps, infidelity, error

사용법:
1. 아래 SWEEP_FOLDER 변수에 분석할 폴더 경로를 입력
2. python kmh_lieb_module/6-analyze_infidelity_vs_reps.py 실행
3. 결과는 해당 폴더에 infidelity_vs_reps_J2=X_s=Y.csv로 저장됨

주의사항:
- s=0 sector의 경우, VQD E0만 사용 (E1은 s=1 sector이므로 제외)
- s=1 sector의 경우, VQD E0만 사용 (E1은 s=0 sector이므로 제외)
"""

import os
import sys
import pickle
import numpy as np
import csv
import re
from pathlib import Path
from qiskit.quantum_info import Statevector

# Import from kmh_j1j2_lieb_minimal
from kmh_j1j2_lieb_minimal import (
    pos1, E1, pos2, E2, pos4, E4,
    build_J1J2_spin_pauli,
    build_ansatz,
    find_NNN_pairs
)

# Import ED function from 2-extract_ed_energies
# We'll define it inline since it's in a different module
def ED_energy_all_states(H, compute_stot=True):
    """
    Exact diagonalization to get ALL eigenstates individually (not grouped by degeneracy).

    This is needed for VQD comparison because VQD finds orthogonal states within
    degenerate manifolds, so we need to extract all individual eigenstates.

    Returns:
    --------
    dict with 'energies', 'states', and 'stot_values' (all as lists of individual states)
    """
    from qiskit.quantum_info import SparsePauliOp

    def compute_s_squared_expectation(state_vector, n_qubits):
        """Compute <S²> for a given state."""
        # Build total spin operators
        def build_total_spin_op(axis, n_qubits):
            """Build S_axis = (1/2) * Σ_i σ_axis_i"""
            terms = []
            for i in range(n_qubits):
                pauli_str = ['I'] * n_qubits
                pauli_str[i] = axis
                terms.append((''.join(pauli_str), 0.5))
            return SparsePauliOp.from_list(terms)

        # Build S_x, S_y, S_z
        S_x = build_total_spin_op('X', n_qubits)
        S_y = build_total_spin_op('Y', n_qubits)
        S_z = build_total_spin_op('Z', n_qubits)

        # Compute S² = S_x² + S_y² + S_z²
        S_squared = (S_x @ S_x) + (S_y @ S_y) + (S_z @ S_z)
        S_squared_matrix = S_squared.to_matrix()

        # Compute expectation value
        s_squared_exp = np.real(np.vdot(state_vector, S_squared_matrix @ state_vector))

        # Solve S(S+1) = s_squared_exp for S
        s_tot = (-1 + np.sqrt(1 + 4 * s_squared_exp)) / 2

        return s_tot, s_squared_exp

    vals, vecs = np.linalg.eigh(H.to_matrix())
    n_qubits = H.num_qubits

    energies = []
    states = []
    stot_values = []

    # Extract ALL individual eigenstates
    for i in range(len(vals)):
        energy = vals[i]
        state_vec = vecs[:, i]

        energies.append(energy)
        states.append(state_vec)

        # Compute S_tot if requested
        if compute_stot:
            s_tot, s_squared = compute_s_squared_expectation(state_vec, n_qubits)
            stot_values.append(s_tot)

    result = {
        "energies": energies,
        "states": states,
    }

    if compute_stot:
        result["stot_values"] = stot_values

    return result


# ============================================================================
# 여기에 폴더 경로를 입력하세요
# 예: "kmh_lieb_module/results/ed_vqd_L1_J2=0.3_s=0_repsSweep"
# ============================================================================
SWEEP_FOLDER = "kmh_lieb_module/results/ed_vqd_L1_J2=0.7_s=1_repsSweep_iter10000"
# ============================================================================


def parse_folder_name(folder_name):
    """폴더 이름에서 J2, s 값을 추출"""
    match = re.search(r'J2=([\d.]+)_s=(\d+)', folder_name)
    if match:
        j2 = float(match.group(1))
        s = int(match.group(2))
        return j2, s
    return None, None


def get_lattice_config(lattice_size):
    """Get lattice configuration."""
    from kmh_j1j2_lieb_minimal import custom_vbs_pairing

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
        mixer_layers = [[(0,1), (2,3), (8,9), (10,11), (16,17), (18,19)],
                    [(1,2), (3,4), (9,10), (11,12), (17,18), (19,20)],
                    [(0,5), (2,6), (4,7), (8,13), (10,14), (12,15)],
                    [(5,8), (6,10), (7,12), (13,16), (14,18), (15,20)]]
        pairs = custom_vbs_pairing('L=4')
    else:
        raise ValueError(f"Unknown lattice size: {lattice_size}")

    return pos, edges, mixer_layers, pairs


def compute_ed_states(lattice_size, J1, J2, s_value):
    """
    ED를 실행하여 s 값에 해당하는 eigenstate들을 추출.

    Note: This extracts ALL individual eigenstates (not grouped by degeneracy)
    and filters by s_value. This is needed for VQD comparison.
    """
    if lattice_size == 'L=1':
        pos, edges = pos1, E1
    elif lattice_size == 'L=2':
        pos, edges = pos2, E2
    elif lattice_size == 'L=4':
        pos, edges = pos4, E4
    else:
        raise ValueError(f"Unknown lattice size: {lattice_size}")

    H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    ed_results = ED_energy_all_states(H_spin, compute_stot=True)

    energies = ed_results['energies']
    states = ed_results['states']
    stot_values = ed_results['stot_values']

    filtered_states = []
    filtered_energies = []
    for i, (energy, state, stot) in enumerate(zip(energies, states, stot_values)):
        s_rounded = int(round(stot))
        if s_rounded == s_value:
            filtered_states.append(state)
            filtered_energies.append(energy)
            print(f"  State {i}: E={energy:.8f}, S_tot={stot:.4f} (s={s_rounded}) -> included")
        else:
            print(f"  State {i}: E={energy:.8f}, S_tot={stot:.4f} (s={s_rounded}) -> excluded")

    return filtered_states, filtered_energies


def reconstruct_statevector(params, lattice_size, J1, J2, reps, initialization='singlet'):
    """Reconstruct statevector from optimized parameters."""
    pos, edges, mixer_layers, pairs = get_lattice_config(lattice_size)
    H_spin, info = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    nn_edges = info['NN']
    nnn_edges = info['NNN']

    n = len(pos)
    ans_parametric, init_circuit = build_ansatz(
        p_layers=reps,
        n=n,
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs,
        return_init=True,
        initialization=initialization
    )

    full_circuit = init_circuit.compose(ans_parametric)
    bound_circuit = full_circuit.assign_parameters(params)
    statevector = Statevector(bound_circuit)

    return statevector


def compute_fidelity(state1, state2):
    """Compute fidelity between two states."""
    if isinstance(state1, Statevector):
        state1 = state1.data
    if isinstance(state2, Statevector):
        state2 = state2.data

    overlap = np.abs(np.vdot(state1, state2))
    fidelity = overlap ** 2
    return fidelity


def analyze_infidelity_vs_reps(sweep_folder):
    """
    repsSweep 폴더를 분석하여 infidelity vs reps CSV 파일 생성
    """
    sweep_path = Path(sweep_folder)

    if not sweep_path.exists():
        print(f"❌ Error: Folder not found: {sweep_folder}")
        return

    print("="*70)
    print("Infidelity vs Reps Analysis")
    print("="*70)
    print(f"Sweep folder: {sweep_folder}")

    # Parse folder name to get J2 and s values
    folder_name = sweep_path.name
    J2, s_value = parse_folder_name(folder_name)

    if J2 is None or s_value is None:
        print(f"❌ Error: Could not parse J2 and s from folder name: {folder_name}")
        return

    print(f"Parameters: J2={J2}, s={s_value}")

    # Fixed parameters
    lattice_size = 'L=1'
    J1 = 1.0
    initialization = 'singlet' if s_value == 0 else 'triplet'

    print(f"Lattice: {lattice_size}, J1={J1}, initialization={initialization}")

    # Step 1: Compute ED states and filter by s value
    print("\n[1] Computing ED states...")
    if lattice_size == 'L=1':
        pos, edges = pos1, E1
    elif lattice_size == 'L=2':
        pos, edges = pos2, E2
    elif lattice_size == 'L=4':
        pos, edges = pos4, E4
    else:
        raise ValueError(f"Unknown lattice size: {lattice_size}")

    H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    ed_results = ED_energy_all_states(H_spin, compute_stot=True)

    energies = ed_results['energies']
    states = ed_results['states']
    stot_values = ed_results['stot_values']

    # Filter ED states by s value
    ed_states = []
    ed_energies = []
    for i, (energy, state, stot) in enumerate(zip(energies, states, stot_values)):
        s_rounded = int(round(stot))

        if s_rounded == s_value:
            ed_states.append(state)
            ed_energies.append(energy)
            print(f"  State {i}: Energy={energy:.8f}, S_tot={stot:.4f} (s={s_rounded}) -> included")
        else:
            print(f"  State {i}: Energy={energy:.8f}, S_tot={stot:.4f} (s={s_rounded}) -> excluded")

    print(f"\nFound {len(ed_states)} ED states with s={s_value}")

    # Print summary of unique energy levels
    unique_energies = []
    for e in ed_energies:
        if not any(np.isclose(e, ue, atol=1e-9) for ue in unique_energies):
            unique_energies.append(e)

    print(f"Unique energy levels in s={s_value} sector:")
    for i, e in enumerate(unique_energies[:5]):  # Show first 5
        deg = sum(1 for ee in ed_energies if np.isclose(ee, e, atol=1e-9))
        print(f"  Level {i}: E={e:.8f} (degeneracy: {deg})")

    if len(ed_states) == 0:
        print(f"❌ Error: No ED states found with s={s_value}")
        return

    # Step 2: Find all reps folders
    print("\n[2] Finding reps folders...")
    reps_folders = []
    for item in sweep_path.iterdir():
        if item.is_dir() and 'reps=' in item.name:
            match = re.search(r'reps=(\d+)', item.name)
            if match:
                reps_value = int(match.group(1))
                reps_folders.append((reps_value, item))

    reps_folders.sort(key=lambda x: x[0])
    print(f"Found {len(reps_folders)} reps folders: {[r for r, _ in reps_folders]}")

    if len(reps_folders) == 0:
        print("❌ Error: No reps folders found")
        return

    # Step 3: Process each reps folder
    print("\n[3] Processing each reps folder...")
    results = []

    for reps_value, reps_folder in reps_folders:
        print(f"\n  Processing reps={reps_value}...")

        # Find all e*_state.pkl files
        pkl_files = sorted(reps_folder.glob("e*_state.pkl"))

        if len(pkl_files) == 0:
            print(f"    ⚠️  No pkl files found in {reps_folder.name}")
            continue

        print(f"    Found {len(pkl_files)} pkl files")

        # Compute infidelity for each level
        # VQD e0, e1, e2... correspond to 1st, 2nd, 3rd... s-filtered ED states
        infidelities_dict = {'reps': reps_value}

        for pkl_file in sorted(pkl_files):
            # Extract level index from filename (e.g., e0_state.pkl -> 0)
            match = re.search(r'e(\d+)_state\.pkl', pkl_file.name)
            if not match:
                continue

            vqd_level_idx = int(match.group(1))

            # Load VQD state
            with open(pkl_file, 'rb') as f:
                vqd_data = pickle.load(f)

            # Compute infidelity for all seeds
            infidelities_for_seeds = []

            # Use all_seed_results if available, otherwise use best params
            if 'all_seed_results' in vqd_data and len(vqd_data['all_seed_results']) > 0:
                for seed_result in vqd_data['all_seed_results']:
                    params = seed_result['params']
                    vqd_state = reconstruct_statevector(
                        params, lattice_size, J1, J2, reps_value, initialization
                    )

                    # For degenerate manifolds, find the maximum fidelity with any ED state
                    # in the same energy level
                    # First, determine which energy level this VQD state should correspond to
                    if vqd_level_idx < len(unique_energies):
                        target_energy = unique_energies[vqd_level_idx]

                        # Find all ED states with this energy
                        degenerate_ed_states = [
                            ed_states[i] for i in range(len(ed_states))
                            if np.isclose(ed_energies[i], target_energy, atol=1e-9)
                        ]

                        # Compute fidelity with all degenerate states and take maximum
                        max_fidelity = 0.0
                        for ed_state in degenerate_ed_states:
                            fidelity = compute_fidelity(ed_state, vqd_state)
                            max_fidelity = max(max_fidelity, fidelity)

                        infidelity = 1.0 - max_fidelity
                        infidelities_for_seeds.append(infidelity)
                    else:
                        # If VQD level exceeds available unique energy levels, skip
                        continue
            else:
                # Fallback to single best params
                params = vqd_data['params']
                vqd_state = reconstruct_statevector(
                    params, lattice_size, J1, J2, reps_value, initialization
                )

                # Same logic for single params
                if vqd_level_idx < len(unique_energies):
                    target_energy = unique_energies[vqd_level_idx]

                    degenerate_ed_states = [
                        ed_states[i] for i in range(len(ed_states))
                        if np.isclose(ed_energies[i], target_energy, atol=1e-9)
                    ]

                    max_fidelity = 0.0
                    for ed_state in degenerate_ed_states:
                        fidelity = compute_fidelity(ed_state, vqd_state)
                        max_fidelity = max(max_fidelity, fidelity)

                    infidelity = 1.0 - max_fidelity
                    infidelities_for_seeds.append(infidelity)
                else:
                    continue

            if len(infidelities_for_seeds) == 0:
                continue

            # Compute mean and std
            mean_infidelity = np.mean(infidelities_for_seeds)
            std_infidelity = np.std(infidelities_for_seeds) if len(infidelities_for_seeds) > 1 else 0.0

            # Store infidelity and error for this level
            infidelities_dict[f'infidelity_e{vqd_level_idx}'] = mean_infidelity
            infidelities_dict[f'error_e{vqd_level_idx}'] = std_infidelity

            print(f"    {pkl_file.name}: 1-F={mean_infidelity:.8e} ± {std_infidelity:.8e} (n={len(infidelities_for_seeds)} seeds)")

        # Add to results
        if len(infidelities_dict) > 1:  # More than just 'reps' key
            results.append(infidelities_dict)

    # Step 4: Save results to CSV
    if len(results) == 0:
        print("\n❌ Error: No results to save")
        return

    output_csv = sweep_path / f"infidelity_vs_reps_J2={J2}_s={s_value}.csv"

    print(f"\n[4] Saving results to {output_csv}...")

    # Get all column names (reps + all infidelity_e* and error_e* columns)
    all_keys = set()
    for result in results:
        all_keys.update(result.keys())

    # Sort keys: 'reps' first, then interleave 'infidelity_e0', 'error_e0', 'infidelity_e1', 'error_e1', etc.
    infidelity_keys = sorted([k for k in all_keys if k.startswith('infidelity_e')],
                             key=lambda x: int(x.split('_e')[1]))
    error_keys = sorted([k for k in all_keys if k.startswith('error_e')],
                        key=lambda x: int(x.split('_e')[1]))

    # Interleave infidelity and error columns
    sorted_keys = ['reps']
    for inf_key, err_key in zip(infidelity_keys, error_keys):
        sorted_keys.append(inf_key)
        sorted_keys.append(err_key)

    with open(output_csv, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=sorted_keys)
        writer.writeheader()
        writer.writerows(results)

    print(f"✅ Results saved to: {output_csv}")
    print("="*70)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        sweep_folder = sys.argv[1]
    else:
        sweep_folder = SWEEP_FOLDER

    analyze_infidelity_vs_reps(sweep_folder)

