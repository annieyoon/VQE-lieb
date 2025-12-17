"""
J2 sweep에서 각 J2 값에 대한 magnetization M_s^2 계산 스크립트 (S=1 sector)
VQD E0 ground state에 대해 <S²> 값을 계산하여 CSV로 저장합니다.
"""

import numpy as np
import pickle
import os
import csv
from pathlib import Path
from qiskit.quantum_info import SparsePauliOp, Statevector

# Import from local module
from kmh_j1j2_lieb_minimal import (
    pos1, E1, pos2, E2, pos4, E4,
    build_J1J2_spin_pauli, build_ansatz, custom_vbs_pairing
)


def get_lattice_config(lattice_size):
    """Get lattice configuration for different sizes."""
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


def reconstruct_statevector(params, lattice_size, J1, J2, reps, initialization='triplet'):
    """Reconstruct statevector from optimized parameters."""
    pos, edges, mixer_layers, pairs = get_lattice_config(lattice_size)
    
    # Build Hamiltonian to get NN and NNN edges
    H_spin, info = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    nn_edges = info['NN']
    nnn_edges = info['NNN']
    
    # Build ansatz circuit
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
    
    # Compose full circuit
    ans = init_circuit.compose(ans_parametric)
    
    # Bind parameters and get statevector
    bound_circuit = ans.assign_parameters(params)
    statevector = Statevector(bound_circuit)
    
    return statevector


def compute_s_squared_expectation(statevector, n_qubits):
    """
    Compute <S²> = <(S_x² + S_y² + S_z²)> for a given state.
    
    For spin-1/2 system: S_i = (1/2) * σ_i
    S² = (1/4) * (Σ_i σ_i)²
    
    Returns S_tot and s_squared_exp where S² = S_tot(S_tot + 1)
    """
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
    
    # Get state vector as numpy array
    state_vector = statevector.data
    
    # Compute expectation value
    s_squared_exp = np.real(np.vdot(state_vector, S_squared_matrix @ state_vector))
    
    # Solve S(S+1) = s_squared_exp for S
    # S² - S - s_squared_exp = 0
    # S = (1 + sqrt(1 + 4*s_squared_exp)) / 2
    s_tot = (-1 + np.sqrt(1 + 4 * s_squared_exp)) / 2
    
    return s_tot, s_squared_exp


def extract_j2_from_dirname(dirname):
    """Extract J2 value from directory name like 'J2_0.1'"""
    try:
        return float(dirname.split('_')[1])
    except:
        return None


def main():
    # 결과 디렉토리 경로 (s1_parallel)
    base_dir = Path("results/J2_sweep/J2_sweep_s1_parallel")

    if not base_dir.exists():
        print(f"Error: Directory {base_dir} does not exist!")
        return

    # J2 값과 M_s^2 값을 저장할 리스트
    results = []

    # 모든 J2_* 디렉토리를 찾아서 처리
    j2_dirs = sorted([d for d in base_dir.iterdir() if d.is_dir() and d.name.startswith('J2_')])

    print(f"Found {len(j2_dirs)} J2 directories")
    print("=" * 70)

    for j2_dir in j2_dirs:
        j2_value = extract_j2_from_dirname(j2_dir.name)
        if j2_value is None:
            print(f"Warning: Could not extract J2 value from {j2_dir.name}")
            continue

        # e0_state.pkl 파일 경로
        e0_state_file = j2_dir / "e0_state.pkl"

        if not e0_state_file.exists():
            print(f"Warning: {e0_state_file} does not exist, skipping...")
            continue

        # pkl 파일 로드
        try:
            with open(e0_state_file, 'rb') as f:
                e0_data = pickle.load(f)

            # VQD 파라미터 및 설정 추출
            params = e0_data['params']
            lattice_size = e0_data['lattice_size']
            J1 = e0_data['J1']
            J2_from_file = e0_data['J2']
            reps = e0_data['reps']
            energy = e0_data['energy']

            # State vector 재구성 (triplet initialization for S=1 sector)
            print(f"Processing J2 = {j2_value:.1f} (J1={J1}, reps={reps})...", end=" ")
            statevector = reconstruct_statevector(params, lattice_size, J1, J2_from_file, reps, initialization='triplet')

            # Number of qubits
            n_qubits = statevector.num_qubits

            # M_s^2 계산
            s_tot, s_squared_exp = compute_s_squared_expectation(statevector, n_qubits)

            results.append({
                'J2': j2_value,
                'Ms_squared': s_squared_exp,
                'S_tot': s_tot,
                'Energy': energy
            })

            print(f"M_s^2 = {s_squared_exp:.8f}, S_tot = {s_tot:.4f}, E0 = {energy:.8f}")

        except Exception as e:
            print(f"\nError processing {j2_dir.name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # 결과를 J2 값으로 정렬
    results.sort(key=lambda x: x['J2'])

    # CSV 파일로 저장
    output_file = base_dir / "magnetization_vs_j2.csv"

    with open(output_file, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['J2', 'Ms_squared', 'S_tot', 'Energy'])
        for result in results:
            writer.writerow([result['J2'], result['Ms_squared'], result['S_tot'], result['Energy']])

    print("=" * 70)
    print(f"Results saved to: {output_file}")
    print(f"Total {len(results)} data points processed")

    # 결과 요약 출력
    print("\n" + "=" * 70)
    print("Summary:")
    print("=" * 70)
    print(f"{'J2':<10} {'Ms_squared':<15} {'S_tot':<10} {'Energy':<15}")
    print("-" * 70)
    for result in results:
        print(f"{result['J2']:<10.1f} {result['Ms_squared']:<15.8f} {result['S_tot']:<10.4f} {result['Energy']:<15.8f}")


if __name__ == "__main__":
    main()

