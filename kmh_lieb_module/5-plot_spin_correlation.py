"""
Spin Correlation Heatmap Plotter

Usage:
    python 5-plot_spin_correlation.py <path_to_state.pkl>

Example:
    python 5-plot_spin_correlation.py results/ed_vqd_L1_J2=0.3_s=0/e0_state.pkl
"""

import sys
import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from matplotlib.patches import Circle
from qiskit.quantum_info import Statevector, Pauli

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


def reconstruct_statevector(params, lattice_size, J1, J2, reps, initialization='singlet'):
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


def compute_spin_correlation(statevector, num_qubits):
    """
    Compute spin-spin correlation matrix <S_i · S_j> for all qubit pairs.
    S_i · S_j = (1/4) * (X_i X_j + Y_i Y_j + Z_i Z_j)
    """
    correlation_matrix = np.zeros((num_qubits, num_qubits))
    
    # Diagonal elements: <S_i · S_i> = 3/4 for spin-1/2
    for i in range(num_qubits):
        correlation_matrix[i, i] = 0.75
    
    # Off-diagonal elements
    for i in range(num_qubits):
        for j in range(i + 1, num_qubits):
            # Compute <X_i X_j>
            pauli_xx = ['I'] * num_qubits
            pauli_xx[i] = 'X'
            pauli_xx[j] = 'X'
            pauli_xx_str = ''.join(reversed(pauli_xx))
            exp_xx = statevector.expectation_value(Pauli(pauli_xx_str)).real
            
            # Compute <Y_i Y_j>
            pauli_yy = ['I'] * num_qubits
            pauli_yy[i] = 'Y'
            pauli_yy[j] = 'Y'
            pauli_yy_str = ''.join(reversed(pauli_yy))
            exp_yy = statevector.expectation_value(Pauli(pauli_yy_str)).real
            
            # Compute <Z_i Z_j>
            pauli_zz = ['I'] * num_qubits
            pauli_zz[i] = 'Z'
            pauli_zz[j] = 'Z'
            pauli_zz_str = ''.join(reversed(pauli_zz))
            exp_zz = statevector.expectation_value(Pauli(pauli_zz_str)).real
            
            # S_i · S_j = (1/4) * (XX + YY + ZZ)
            correlation = 0.25 * (exp_xx + exp_yy + exp_zz)
            correlation_matrix[i, j] = correlation
            correlation_matrix[j, i] = correlation
    
    return correlation_matrix


def plot_correlation_heatmap(correlation_matrix, save_path, title_info, nn_edges=None, nnn_edges=None):
    """Plot and save spin correlation heatmap with NN and NNN edges marked."""
    fig, ax = plt.subplots(figsize=(10, 8))

    # Plot heatmap
    sns.heatmap(correlation_matrix, annot=True, fmt='.3f', cmap='RdBu_r',
                center=0, vmin=-0.75, vmax=0.75, square=True,
                cbar_kws={'label': r'$\langle \vec{S}_i \cdot \vec{S}_j \rangle$'},
                ax=ax)

    # Mark next-nearest neighbor pairs with dashed circles (draw first so NN circles are on top)
    if nnn_edges is not None:
        for (i, j) in nnn_edges:
            # Draw dashed circle at (j+0.5, i+0.5)
            circle1 = Circle((j+0.5, i+0.5), 0.35, color='gray', fill=False,
                           linewidth=1.5, linestyle='--')
            ax.add_patch(circle1)
            # Also mark the symmetric position
            if i != j:
                circle2 = Circle((i+0.5, j+0.5), 0.35, color='gray', fill=False,
                               linewidth=1.5, linestyle='--')
                ax.add_patch(circle2)

    # Mark nearest neighbor pairs with solid circles
    if nn_edges is not None:
        for (i, j) in nn_edges:
            # Draw circle at (j+0.5, i+0.5) - note the swap for heatmap coordinates
            circle1 = Circle((j+0.5, i+0.5), 0.35, color='black', fill=False, linewidth=2)
            ax.add_patch(circle1)
            # Also mark the symmetric position
            if i != j:
                circle2 = Circle((i+0.5, j+0.5), 0.35, color='black', fill=False, linewidth=2)
                ax.add_patch(circle2)

    ax.set_xlabel('Qubit Index j', fontsize=12)
    ax.set_ylabel('Qubit Index i', fontsize=12)
    ax.set_title(f'Spin-Spin Correlation Matrix\n{title_info}\n(○ = NN, - - = NNN)',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"✅ Heatmap saved to: {save_path}")
    plt.close()


if __name__ == "__main__":

    pkl_path = "kmh_lieb_module/results/ed_vqd_L1_J2=0.3_s=0/e0_state.pkl"

    if not os.path.exists(pkl_path):
        print(f"❌ Error: File not found: {pkl_path}")
        sys.exit(1)

    print("="*70)
    print("Spin Correlation Heatmap Plotter")
    print("="*70)
    print(f"Loading state from: {pkl_path}")

    # Load pickle file
    with open(pkl_path, 'rb') as f:
        state_data = pickle.load(f)

    # Extract parameters
    params = state_data['params']
    lattice_size = state_data['lattice_size']
    J1 = state_data['J1']
    J2 = state_data['J2']
    reps = state_data['reps']
    level = state_data.get('level', 0)
    energy = state_data['energy']

    print(f"Lattice: {lattice_size}, J1={J1}, J2={J2}, reps={reps}")
    print(f"Energy level: E{level} = {energy:.8f}")
    print(f"Number of parameters: {len(params)}")

    # Get NN and NNN edges for marking on heatmap
    pos, edges, _, _ = get_lattice_config(lattice_size)
    _, info = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    nn_edges = info['NN']
    nnn_edges = info['NNN']
    print(f"Nearest neighbor (NN) edges: {nn_edges}")
    print(f"Next-nearest neighbor (NNN) edges: {nnn_edges}")

    # Reconstruct statevector
    print("\nReconstructing statevector...")
    statevector = reconstruct_statevector(params, lattice_size, J1, J2, reps)
    num_qubits = statevector.num_qubits
    print(f"Number of qubits: {num_qubits}")

    # Compute spin correlation
    print("Computing spin correlation matrix...")
    correlation_matrix = compute_spin_correlation(statevector, num_qubits)

    # Prepare output path (same directory as input pkl file)
    pkl_file = Path(pkl_path)
    output_dir = pkl_file.parent
    output_filename = f"{pkl_file.stem}_spin_correlation.png"
    output_path = output_dir / output_filename

    # Plot heatmap
    print("Plotting heatmap with NN and NNN edges marked...")
    title_info = f"{lattice_size}, J1={J1}, J2={J2}, E{level}={energy:.6f}"
    plot_correlation_heatmap(correlation_matrix, str(output_path), title_info,
                            nn_edges=nn_edges, nnn_edges=nnn_edges)

    print("\n" + "="*70)
    print("✅ Done!")
    print("="*70)

