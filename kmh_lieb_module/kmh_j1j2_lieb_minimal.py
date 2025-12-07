"""
Minimal version of kmh_j1j2_lieb.py for verify_ed_vs_vqd.py
Contains only essential functions needed for ED vs VQD comparison.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQD
from qiskit_algorithms.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler, StatevectorEstimator
from qiskit_algorithms.state_fidelities import ComputeUncompute


#####################################################
# Lieb lattice geometries
#####################################################

def _sort_edge(a, b): 
    return (a, b) if a < b else (b, a)

def lieb_L1():
    """L=1 Lieb lattice: 8 sites"""
    pos = {
        0:(0,2), 1:(1,2), 2:(2,2),
        3:(0,1), 4:(2,1),
        5:(0,0), 6:(1,0), 7:(2,0),
    }
    edges = [
        (0,1),(1,2),
        (5,6),(6,7),
        (0,3),(3,5),
        (2,4),(4,7),
    ]
    edges = sorted({_sort_edge(*e) for e in edges})
    return pos, edges

def lieb_L2():
    """L=2 Lieb lattice: 13 sites"""
    pos = {
        0:(0,4), 1:(1,4), 2:(2,4), 3:(3,4), 4:(4,4),
        5:(0,3), 6:(2,3), 7:(4,3),
        8:(0,2), 9:(1,2), 10:(2,2), 11:(3,2), 12:(4,2),
    }
    edges = [
        (0,1),(1,2),(2,3),(3,4),
        (8,9),(9,10),(10,11),(11,12),
        (0,5),(5,8),
        (2,6),(6,10),
        (4,7),(7,12),
    ]
    edges = sorted({_sort_edge(*e) for e in edges})
    return pos, edges

def lieb_L4():
    """L=4 Lieb lattice: 21 sites"""
    pos = {}
    # y=4 top row: 0..4 at x=0..4
    for i,x in enumerate(range(0,5)):
        pos[i] = (x,4)
    # y=3 vertical nodes: 5 at x=0, 6 at x=2, 7 at x=4
    pos[5]=(0,3); pos[6]=(2,3); pos[7]=(4,3)
    # y=2 middle row: 8..12 at x=0..4
    for k,x in enumerate(range(0,5), start=8):
        pos[k]=(x,2)
    # y=1 vertical nodes: 13 at x=0, 14 at x=2, 15 at x=4
    pos[13]=(0,1); pos[14]=(2,1); pos[15]=(4,1)
    # y=0 bottom row: 16..20 at x=0..4
    for k,x in enumerate(range(0,5), start=16):
        pos[k]=(x,0)

    edges = [
        (0,1),(1,2),(2,3),(3,4),
        (8,9),(9,10),(10,11),(11,12),
        (16,17),(17,18),(18,19),(19,20),
        (0,5),(5,8),(8,13),(13,16),
        (2,6),(6,10),(10,14),(14,18),
        (4,7),(7,12),(12,15),(15,20),
    ]
    edges = sorted({_sort_edge(*e) for e in edges})
    return pos, edges


#####################################################
# NNN pairs
#####################################################

def find_NNN_pairs(edges):
    """Return NNN edges for Lieb lattice"""
    nnn_edges = []
    if len(edges) >= 8:  # L1
        nnn_edges += [(1,3), (1,4), (3,6), (4,6)]
    if len(edges) >= 14:  # L2
        nnn_edges += [(1,5), (1,6), (3,6), (3,7), (5,9), (6,9), (6,11), (7,11)]
    if len(edges) >= 20:  # L4
        nnn_edges += [
            (9,13), (9,14), (11,14), (11,15),
            (13,17), (14,17), (14,19), (15,19)
        ]
    nnn_paths = {}
    return nnn_edges, nnn_paths


# Create lattice instances
pos1, E1 = lieb_L1()
pos2, E2 = lieb_L2()
pos4, E4 = lieb_L4()


#####################################################
# Hamiltonian
#####################################################

def build_J1J2_spin_pauli(pos, edges, J1=1.0, J2=0.0):
    """
    Build J1-J2 Heisenberg Hamiltonian:
    H = J1 ∑_<i,j> (XX+YY+ZZ)/4 + J2 ∑_{NNN} (XX+YY+ZZ)/4
    """
    sites = sorted(pos.keys())
    n = len(sites)
    site_index = {i: idx for idx, i in enumerate(sites)}
    NN = sorted({_sort_edge(u, v) for u, v in edges})
    NNN, _ = find_NNN_pairs(edges)

    def twoq_axis_label(i_site, j_site, axis):
        s = ['I'] * n
        a = site_index[i_site]; b = site_index[j_site]
        s[n-1-a] = axis; s[n-1-b] = axis
        return ''.join(s)

    terms = []
    # J1 on NN
    for (a, b) in NN:
        for ax in 'XYZ':
            terms.append((twoq_axis_label(a, b, ax), J1/4))
    # J2 on NNN
    for (a, b) in NNN:
        for ax in 'XYZ':
            terms.append((twoq_axis_label(a, b, ax), J2/4))

    H = SparsePauliOp.from_list(terms).simplify()
    return H, {"n_qubits": n, "NN": NN, "NNN": NNN}


#####################################################
# Exact Diagonalization
#####################################################

def ED_energy(H, compute_sz=False):
    """
    Exact diagonalization to get ground and excited states

    Parameters:
    -----------
    H : SparsePauliOp
        Hamiltonian
    compute_sz : bool
        If True, compute and print S_z quantum number for each state

    Returns:
    --------
    dict with 'energies', 'states', 'degeneracies', and optionally 'sz_values'
    """
    from qiskit.quantum_info import SparsePauliOp, Pauli

    vals, vecs = np.linalg.eigh(H.to_matrix())
    n_qubits = H.num_qubits

    # Helper function to compute S_z expectation value
    def compute_sz_expectation(state_vector):
        """Compute <S_z> = (1/2) * sum_i <Z_i>"""
        sz_total = 0.0
        for i in range(n_qubits):
            # Build Z operator on qubit i
            pauli_str = ['I'] * n_qubits
            pauli_str[i] = 'Z'
            z_op = SparsePauliOp(Pauli(''.join(pauli_str)))
            z_matrix = z_op.to_matrix()

            # Compute expectation value
            z_exp = np.real(np.vdot(state_vector, z_matrix @ state_vector))
            sz_total += 0.5 * z_exp
        return sz_total

    # Ground state
    e0 = vals.min()
    mask = np.isclose(vals, e0, atol=1e-9)
    G0 = vecs[:, mask]
    kdeg0 = G0.shape[1] if G0.ndim > 1 else 1

    if compute_sz:
        sz0 = compute_sz_expectation(G0[:, 0] if kdeg0 > 1 else G0)
        print(f"E0_exact = {e0:.6f}  (degeneracy k={kdeg0}, S_z={sz0:.4f})")
    else:
        print(f"E0_exact = {e0:.6f}  (ground degeneracy k={kdeg0})")

    # 1st excited
    vals_remaining = vals[~mask]
    vecs_remaining = vecs[:, ~mask]
    e1 = vals_remaining.min()
    mask1 = np.isclose(vals_remaining, e1, atol=1e-9)
    G1 = vecs_remaining[:, mask1]
    kdeg1 = np.sum(mask1) if mask1.ndim == 1 else mask1.shape[1]

    if compute_sz:
        sz1 = compute_sz_expectation(G1[:, 0] if kdeg1 > 1 else G1)
        print(f"E1_exact = {e1:.6f}  (degeneracy k={kdeg1}, S_z={sz1:.4f})")
    else:
        print(f"E1_exact = {e1:.6f}  (1st excited degeneracy k={kdeg1})")

    # 2nd excited
    vals_remaining = vals_remaining[~mask1]
    vecs_remaining = vecs_remaining[:, ~mask1]
    e2 = vals_remaining.min()
    mask2 = np.isclose(vals_remaining, e2, atol=1e-9)
    G2 = vecs_remaining[:, mask2]
    kdeg2 = np.sum(mask2) if mask2.ndim == 1 else mask2.shape[1]

    if compute_sz:
        sz2 = compute_sz_expectation(G2[:, 0] if kdeg2 > 1 else G2)
        print(f"E2_exact = {e2:.6f}  (degeneracy k={kdeg2}, S_z={sz2:.4f})")
    else:
        print(f"E2_exact = {e2:.6f}  (2nd excited degeneracy k={kdeg2})")

    result = {
        "energies": [e0, e1, e2],
        "states": [G0, G1, G2],
        "degeneracies": [kdeg0, kdeg1, kdeg2],
    }

    if compute_sz:
        result["sz_values"] = [sz0, sz1, sz2]

    return result


#####################################################
# VBS pairing
#####################################################

def custom_vbs_pairing(name: str):
    """Custom VBS pairing for Lieb lattices"""
    if name == 'L=1':
        pairs = [(0, 1), (2, 4), (3, 5), (6, 7)]
        print(f"L=1 Custom Pairing: {pairs}")
        return pairs
    elif name == 'L=2':
        pairs = [(0, 1), (2, 3), (4, 7), (5, 8), (9, 10), (11, 12)]
        print(f"L=2 Custom Pairing: {pairs} (unpaired: 6)")
        return pairs
    elif name == 'L=4':
        pairs = [
            (0, 1), (2, 3), (4,7), (5,8), (6, 10), (12, 15),
            (13, 16), (17, 18), (19, 20)
        ]
        print(f"L=4 Custom Pairing: {pairs} (unpaired: 10 and others)")
        return pairs
    else:
        raise ValueError(f"Unknown lattice: {name}")


#####################################################
# Ansatz building
#####################################################

def heis_pair(qc, theta, i, j):
    """Apply Heisenberg pair gate: exp(-iθ(XX+YY+ZZ))"""
    qc.rxx(2*theta, i, j)
    qc.ryy(2*theta, i, j)
    qc.rzz(2*theta, i, j)


def build_singlet_init(n, pairs):
    """Build singlet initialization circuit: (|01⟩-|10⟩)/√2 for each pair"""
    def _prep_singlet_subcircuit():
        qc = QuantumCircuit(2, name="prep_singlet")
        qc.h(0)       # |0⟩ → (|0⟩+|1⟩)/√2
        qc.cx(0,1)    # (|00⟩+|11⟩)/√2 (Bell state)
        qc.x(1)       # (|01⟩+|10⟩)/√2
        qc.z(0)       # (|01⟩-|10⟩)/√2 (singlet!)
        return qc

    init = QuantumCircuit(n, name=f"Init(singlet)")
    sing = _prep_singlet_subcircuit()
    for (i, j) in pairs:
        init = init.compose(sing, qubits=[i, j])
    init.barrier()
    return init


def build_triplet_init(n, pairs):
    """
    Build triplet initialization circuit.

    Strategy: First pair is triplet |T0⟩, rest are singlets.
    This gives total S=1 (one unpaired spin from the triplet).

    - First pair: |T0⟩ = (|01⟩+|10⟩)/√2  (S=1, m_s=0)
    - Other pairs: |S⟩ = (|01⟩-|10⟩)/√2  (S=0)

    Total: S_tot = 1
    """
    def _prep_triplet_subcircuit():
        """Prepare triplet |T0⟩ = (|01⟩+|10⟩)/√2"""
        qc = QuantumCircuit(2, name="prep_triplet")
        qc.h(0)       # |0⟩ → (|0⟩+|1⟩)/√2
        qc.cx(0,1)    # (|00⟩+|11⟩)/√2 (Bell state)
        qc.x(1)       # (|01⟩+|10⟩)/√2
        # No Z gate! This is |T0⟩ = (|01⟩+|10⟩)/√2
        return qc

    def _prep_singlet_subcircuit():
        """Prepare singlet |S⟩ = (|01⟩-|10⟩)/√2"""
        qc = QuantumCircuit(2, name="prep_singlet")
        qc.h(0)       # |0⟩ → (|0⟩+|1⟩)/√2
        qc.cx(0,1)    # (|00⟩+|11⟩)/√2 (Bell state)
        qc.x(1)       # (|01⟩+|10⟩)/√2
        qc.z(0)       # (|01⟩-|10⟩)/√2 (singlet!)
        return qc

    init = QuantumCircuit(n, name=f"Init(triplet)")
    trip = _prep_triplet_subcircuit()
    sing = _prep_singlet_subcircuit()

    for idx, (i, j) in enumerate(pairs):
        if idx == 0:
            # First pair: triplet
            init = init.compose(trip, qubits=[i, j])
        else:
            # Other pairs: singlet
            init = init.compose(sing, qubits=[i, j])

    init.barrier()
    return init


def build_ansatz(
    p_layers,
    n,
    nn_edges,
    nnn_edges,
    mixer_layers,
    pairs=None,
    return_init=False,
    initialization='singlet',
):
    """
    Build parametric ansatz circuit.

    Parameters:
    -----------
    p_layers : int
        Number of layers
    n : int
        Number of qubits
    nn_edges : list
        Nearest-neighbor edges
    nnn_edges : list
        Next-nearest-neighbor edges
    mixer_layers : list
        Mixer edges for each layer
    pairs : list, optional
        Pairs for initialization (required when return_init=True)
    return_init : bool
        If True, return (parametric_circuit, init_circuit)
    initialization : str or bool
        Initialization type:
        - 'singlet' or True: Build singlet initialization (S=0 sector)
        - 'triplet': Build triplet initialization (S=1 sector)
        - False or 'empty': Empty initialization (|000...0⟩ state)

    Returns:
    --------
    QuantumCircuit or tuple of (parametric_circuit, init_circuit)
    """
    def mixer_edges_for_layer(p):
        if not mixer_layers:
            return []
        idx = (p - 1) % len(mixer_layers)
        return mixer_layers[idx]

    # Calculate number of parameters
    num_first_layer = len(nn_edges) + len(nnn_edges)
    num_other_layers = 1 + len(nn_edges) + len(nnn_edges)
    total_params = num_first_layer + (p_layers - 1) * num_other_layers

    params = ParameterVector('θ', total_params)
    qc = QuantumCircuit(n, name="Ansatz(parametric)")
    t = 0

    for p in range(p_layers):
        # (1) Mixer (skip for first layer p=0)
        if p > 0:
            θ0 = params[t]; t += 1
            for (i, j) in mixer_edges_for_layer(p):
                heis_pair(qc, θ0, i, j)

        # (2) NN edge
        for (i, j) in nn_edges:
            θe = params[t]; t += 1
            heis_pair(qc, θe, i, j)

        # (3) NNN edge
        for (i, j) in nnn_edges:
            θe2 = params[t]; t += 1
            heis_pair(qc, θe2, i, j)

        qc.barrier()

    # Return based on flag
    if return_init:
        if pairs is None:
            raise ValueError("pairs must be provided when return_init=True")

        # Build initialization circuit based on type
        # Handle backward compatibility: True -> 'singlet'
        if initialization is True:
            initialization = 'singlet'

        if initialization == 'singlet':
            init = build_singlet_init(n, pairs)
        elif initialization == 'triplet':
            init = build_triplet_init(n, pairs)
        elif initialization is False or initialization == 'empty':
            init = QuantumCircuit(n, name="Init(empty)")
        else:
            raise ValueError(f"Unknown initialization type: {initialization}. "
                           f"Must be 'singlet', 'triplet', False, or 'empty'")

        return qc, init
    else:
        return qc


#####################################################
# Global lattice data
#####################################################

pos1, E1 = lieb_L1()

