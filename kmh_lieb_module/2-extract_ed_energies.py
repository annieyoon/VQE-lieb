"""
ED (Exact Diagonalization) 에너지 추출 스크립트
E0부터 E5까지의 에너지 준위를 추출합니다.
"""

from kmh_j1j2_lieb_minimal import *
import numpy as np
import csv
import os
from datetime import datetime


def compute_s_squared_expectation(state_vector, n_qubits):
    """
    Compute <S²> = <(S_x² + S_y² + S_z²)> for a given state.

    For spin-1/2 system: S_i = (1/2) * σ_i
    S² = (1/4) * (Σ_i σ_i)²

    Returns S_tot where S² = S_tot(S_tot + 1)
    """
    from qiskit.quantum_info import SparsePauliOp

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
    # S² - S - s_squared_exp = 0
    # S = (1 + sqrt(1 + 4*s_squared_exp)) / 2
    s_tot = (-1 + np.sqrt(1 + 4 * s_squared_exp)) / 2

    return s_tot, s_squared_exp


def ED_energy_extended(H, num_levels=6, compute_stot=True):
    """
    Exact diagonalization to get ground and excited states up to num_levels.

    Parameters:
    -----------
    H : SparsePauliOp
        Hamiltonian operator
    num_levels : int
        Number of energy levels to extract (default: 6 for E0-E5)
    compute_stot : bool
        If True, compute total spin S_tot for each state (default: True)

    Returns:
    --------
    dict : Dictionary containing energies, states, degeneracies, and optionally stot_values
    """
    vals, vecs = np.linalg.eigh(H.to_matrix())
    n_qubits = H.num_qubits

    energies = []
    states = []
    degeneracies = []
    stot_values = []

    for level in range(num_levels):
        if len(vals) == 0:
            print(f"Warning: Only {level} energy levels available")
            break

        e_min = vals.min()
        mask = np.isclose(vals, e_min, atol=1e-9)
        G = vecs[:, mask]
        kdeg = G.shape[1] if G.ndim > 1 else 1

        energies.append(e_min)
        states.append(G)
        degeneracies.append(kdeg)

        # Compute S_tot if requested
        if compute_stot:
            state_vec = G[:, 0] if kdeg > 1 else G
            s_tot, s_squared = compute_s_squared_expectation(state_vec, n_qubits)
            stot_values.append(s_tot)
            print(f"E{level}_exact = {e_min:.8f}  (degeneracy k={kdeg}, S_tot={s_tot:.4f})")
        else:
            print(f"E{level}_exact = {e_min:.8f}  (degeneracy k={kdeg})")

        # Remove this energy level for next iteration
        vals = vals[~mask]
        vecs = vecs[:, ~mask]

    result = {
        "energies": energies,
        "states": states,
        "degeneracies": degeneracies,
    }

    if compute_stot:
        result["stot_values"] = stot_values

    return result


def extract_ed_energies(lattice_size='L=1', J1=1.0, J2=0.3, num_levels=6, save_results=True, results_dir=None):
    """
    ED를 실행하여 E0부터 E5까지의 에너지를 추출합니다.
    
    Parameters:
    -----------
    lattice_size : str
        Lattice size ('L=1', 'L=2', or 'L=4')
    J1 : float
        Nearest-neighbor coupling
    J2 : float
        Next-nearest-neighbor coupling
    num_levels : int
        Number of energy levels to extract (default: 6)
    save_results : bool
        Whether to save results to file
    results_dir : str, optional
        Directory to save results
    """
    # Create results directory
    if save_results:
        if results_dir is None:
            base_dir = os.path.join(os.path.dirname(__file__), 'results')
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            results_dir = os.path.join(base_dir, f"ed_energies_{lattice_size.replace('=', '')}_{timestamp}")
        os.makedirs(results_dir, exist_ok=True)
        save_path_csv = os.path.join(results_dir, "ed_energies.csv")
        save_path_txt = os.path.join(results_dir, "ed_energies.txt")
    
    print("="*70)
    print(f"ED Energy Extraction for {lattice_size} Lattice")
    print(f"Parameters: J1={J1}, J2={J2}")
    print("="*70)
    
    # Get lattice configuration
    if lattice_size == 'L=1':
        pos, edges = pos1, E1
    elif lattice_size == 'L=2':
        pos, edges = pos2, E2
    elif lattice_size == 'L=4':
        pos, edges = pos4, E4
    else:
        raise ValueError(f"Unknown lattice size: {lattice_size}")
    
    # Build Hamiltonian
    print("\n[1] Building Hamiltonian...")
    H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    print(f"    Lattice: {lattice_size}")
    print(f"    Number of qubits: {H_spin.num_qubits}")
    print(f"    Number of Pauli terms: {len(H_spin)}")
    
    # Run ED
    print(f"\n[2] Running Exact Diagonalization (ED) for {num_levels} levels...")
    ed_results = ED_energy_extended(H_spin, num_levels=num_levels)
    
    energies = ed_results['energies']
    degeneracies = ed_results['degeneracies']
    stot_values = ed_results.get('stot_values', [])

    # Print summary
    print("\n" + "="*70)
    print("ENERGY LEVELS SUMMARY")
    print("="*70)
    if stot_values:
        for i, (e, deg, s_tot) in enumerate(zip(energies, degeneracies, stot_values)):
            gap = energies[i] - energies[0] if i > 0 else 0.0
            print(f"E{i} = {e:.8f}  (degeneracy: {deg}, S_tot: {s_tot:.4f}, gap from E0: {gap:.8f})")
    else:
        for i, (e, deg) in enumerate(zip(energies, degeneracies)):
            gap = energies[i] - energies[0] if i > 0 else 0.0
            print(f"E{i} = {e:.8f}  (degeneracy: {deg}, gap from E0: {gap:.8f})")
    print("="*70)
    
    # Save results
    if save_results:
        # Save as CSV
        with open(save_path_csv, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Parameter', 'Value'])
            writer.writerow(['Lattice', lattice_size])
            writer.writerow(['J1', J1])
            writer.writerow(['J2', J2])
            writer.writerow(['Num_Levels', num_levels])
            writer.writerow([])

            # Write header with S_tot if available
            if stot_values:
                writer.writerow(['Level', 'Energy', 'Degeneracy', 'S_tot', 'Gap_from_E0'])
                for i, (e, deg, s_tot) in enumerate(zip(energies, degeneracies, stot_values)):
                    gap = e - energies[0] if i > 0 else 0.0
                    writer.writerow([f'E{i}', f'{e:.8f}', deg, f'{s_tot:.4f}', f'{gap:.8f}'])
            else:
                writer.writerow(['Level', 'Energy', 'Degeneracy', 'Gap_from_E0'])
                for i, (e, deg) in enumerate(zip(energies, degeneracies)):
                    gap = e - energies[0] if i > 0 else 0.0
                    writer.writerow([f'E{i}', f'{e:.8f}', deg, f'{gap:.8f}'])

        print(f"\n✅ Results saved to: {save_path_csv}")
    
    return ed_results


if __name__ == "__main__":
    import sys
    
    # Parse command line arguments
    lattice_size = sys.argv[1] if len(sys.argv) > 1 else 'L=1'
    J1 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
    J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5
    num_levels = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    
    if lattice_size not in ['L=1', 'L=2', 'L=4']:
        print(f"Error: Invalid lattice size '{lattice_size}'. Must be 'L=1', 'L=2', or 'L=4'")
        sys.exit(1)
    
    # Run extraction
    results = extract_ed_energies(lattice_size, J1=J1, J2=J2, num_levels=num_levels, save_results=True)

