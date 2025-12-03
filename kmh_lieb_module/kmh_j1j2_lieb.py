import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import List, Tuple, Dict
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import Statevector, SparsePauliOp, Pauli
from tqdm import tqdm
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
import threading
import networkx as nx
import os
from datetime import datetime
from qiskit_algorithms.minimum_eigensolvers import VQE
from qiskit_algorithms import VQD
from qiskit_algorithms.optimizers import SLSQP, COBYLA
#from qiskit.primitives import Estimator as EstimatorV1
#from qiskit.primitives import Sampler as SamplerV1

from qiskit.primitives import StatevectorSampler, StatevectorEstimator
from qiskit_algorithms.state_fidelities import ComputeUncompute


import pickle






#####################################################
# Define Lieb lattice geometries: positions + edges #
#####################################################

def _sort_edge(a,b): 
    return (a,b) if a<b else (b,a)

def lieb_L1():
    """
    L=1 numbering (as fixed earlier):
      0 - 1 - 2
      |       |
      3       4
      |       |
      5 - 6 - 7
    """
    pos = {
        0:(0,2), 1:(1,2), 2:(2,2),
        3:(0,1), 4:(2,1),
        5:(0,0), 6:(1,0), 7:(2,0),
    }
    edges = [
        # top horizontal
        (0,1),(1,2),
        # bottom horizontal
        (5,6),(6,7),
        # verticals
        (0,3),(3,5),
        (2,4),(4,7),
    ]
    edges = sorted({_sort_edge(*e) for e in edges})
    return pos, edges

def lieb_L2():
    """
    L=2 numbering (as you confirmed):
      0 - 1 - 2 - 3 - 4
      |       |       |
      5       6       7
      |       |       |
      8 - 9 - 10 - 11 - 12
    """
    pos = {}
    # y=2 top row: 0..4 at x=0..4
    for i,x in enumerate(range(0,5)):
        pos[i] = (x,2)
    # y=1 middle vertical nodes: 5 at x=0, 6 at x=2, 7 at x=4
    pos[5] = (0,1); pos[6] = (2,1); pos[7] = (4,1)
    # y=0 bottom row: 8..12 at x=0..4
    for k,x in enumerate(range(0,5), start=8):
        pos[k] = (x,0)

    edges = []
    # top horizontal chain
    edges += [(0,1),(1,2),(2,3),(3,4)]
    # bottom horizontal chain
    edges += [(8,9),(9,10),(10,11),(11,12)]
    # vertical columns (only at x=0,2,4)
    edges += [(0,5),(5,8)]      # column x=0
    edges += [(2,6),(6,10)]     # column x=2 (→ 6 connected to 2 and 10)
    edges += [(4,7),(7,12)]     # column x=4 (→ 7 connected to 4 and 12)

    edges = sorted({_sort_edge(*e) for e in edges})
    return pos, edges

def lieb_L4():
    """
    L=4 numbering (as you confirmed):
      0 - 1 - 2 - 3 - 4
      |       |       |
      5       6       7
      |       |       |
      8 - 9 - 10 - 11 - 12
      |       |          |
      13      14         15
      |       |          |
      16 - 17 - 18 - 19 - 20
    """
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

    edges = []
    # horizontals on y=4, y=2, y=0
    edges += [(0,1),(1,2),(2,3),(3,4)]
    edges += [(8,9),(9,10),(10,11),(11,12)]
    edges += [(16,17),(17,18),(18,19),(19,20)]
    # vertical columns at x=0,2,4
    edges += [(0,5),(5,8),(8,13),(13,16)]         # column x=0
    edges += [(2,6),(6,10),(10,14),(14,18)]       # column x=2 (→ 6↔{2,10}, 14↔{10,18})
    edges += [(4,7),(7,12),(12,15),(15,20)]       # column x=4 (→ 7↔{4,12}, 15↔{12,20})

    edges = sorted({_sort_edge(*e) for e in edges})
    return pos, edges

# Plotting function
def plot_lieb(pos, edges, ax=None, title=None):
    if ax is None:
        fig, ax = plt.subplots(figsize=(5,5))
    # draw edges
    for u,v in edges:
        x1,y1 = pos[u]; x2,y2 = pos[v]
        ax.plot([x1,x2],[y1,y2], linewidth=2)
    # draw nodes
    xs = [pos[i][0] for i in pos]
    ys = [pos[i][1] for i in pos]
    ax.scatter(xs, ys, s=200, zorder=3)
    # labels
    for i,(x,y) in pos.items():
        ax.text(x, y+0.10, str(i), ha='center', va='bottom', fontsize=11)
    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title)
    return ax

def build_graph_from_pos_edges(pos, edges):
    """좌표/에지로 네트워크x 그래프를 구성"""
    G = nx.Graph()
    for v in pos: G.add_node(v)                                                 # 노드 추가
    G.add_edges_from(edges)                                                     # 에지 추가
    return G

# ---------- small graph helpers ----------
def build_adj(edges):
    from collections import defaultdict
    G = defaultdict(set)
    for u,v in edges:
        G[u].add(v); G[v].add(u)
    return G

def find_NNN_pairs(edges):
    """
    Return dict nnn_paths[(i,j)] = set(common_neighbors k forming i-k-j with (i,j) not in NN)
    and list of NNN unordered pairs.
    """

    nnn_edges = []

    if len(edges) >= 8: #L1
        nnn_edges += [(1,3), (1,4), (3,6), (4,6)]
    if len(edges) >= 14: #L2
        nnn_edges += [(1,5), (1,6), (3,6), (3,7), (5,9), (6,9), (6,11), (7,11)]
    if len(edges) >= 20: #L4
        nnn_edges += [
            (9,13), (9,14), (11,14), (11,15),
            (13,17), (14,17), (14,19), (15,19)
        ]
    nnn_paths = {} # This should be deleted later

    return nnn_edges, nnn_paths

################# End of Lieb geometry ####################


pos1, E1 = lieb_L1()
pos2, E2 = lieb_L2()
pos4, E4 = lieb_L4()

# Note: Visualization is disabled by default for headless execution
# Uncomment below to plot lattice structures in interactive mode
# fig, axs = plt.subplots(1,3, figsize=(12,4))
# plot_lieb(pos1, E1, ax=axs[0], title="L=1")
# plot_lieb(pos2, E2, ax=axs[1], title="L=2")
# plot_lieb(pos4, E4, ax=axs[2], title="L=4")
# plt.tight_layout()
# plt.show()

# ---------- Optional: pure-spin Heisenberg J1-J2 on spins (1 qubit per site) ----------
def build_J1J2_spin_pauli(pos, edges, J1=1.0, J2=0.0):
    """
    Spin-1/2 Heisenberg on Lieb sites (1 qubit per site):
      H = J1 ∑_<i,j> (XX+YY+ZZ)/4  + J2 ∑_{diag NNN} (XX+YY+ZZ)/4
    J2는 대각선 NNN(↗︎/↙︎, ↖︎/↘︎)만 포함하도록 ansatz와 일치시킨다.
    """
    sites = sorted(pos.keys())
    n = len(sites)
    site_index = {i: idx for idx,i in enumerate(sites)}
    NN = sorted({_sort_edge(u,v) for u,v in edges})
    NNN, _ = find_NNN_pairs(edges)

    def twoq_axis_label(i_site, j_site, axis):
        s = ['I']*n
        a = site_index[i_site]; b = site_index[j_site]
        s[n-1-a] = axis; s[n-1-b] = axis
        return ''.join(s)

    terms=[]
    # J1 on all NN
    for (a,b) in NN:
        for ax in 'XYZ':
            terms.append((twoq_axis_label(a,b,ax), J1/4))
    # J2 on diagonal NNN only (consistent with ansatz channels)
    for (a,b) in NNN:
        for ax in 'XYZ':
            terms.append((twoq_axis_label(a,b,ax), J2/4))

    H = SparsePauliOp.from_list(terms).simplify()
    return H, {"n_qubits": n, "NN": NN, "NNN": NNN}

# ---------- (3) Compile exp(-i * angle * Pauli_string) to a circuit ----------
def evolve_pauli_string(qc: QuantumCircuit, label: str, angle: float):
    """
    Implement U = exp(-i * angle * P(label)).
    For k-qubit P (after basis mapping to Z...Z), use CNOT chain + RZ(2*angle) + uncompute.
    label: Qiskit little-endian string (rightmost char = qubit 0).
    """
    n = qc.num_qubits
    # Which qubits involved?
    qubits = [q for q, ch in enumerate(label[::-1]) if ch!='I']  # reverse: map back to q index
    if not qubits:
        # just global phase; ignore
        return qc

    # Basis change to Z
    basis_ops=[]
    for q in qubits:
        ch = label[n-1-q]
        if ch=='X':
            qc.h(q); basis_ops.append(('X',q))
        elif ch=='Y':
            qc.sdg(q); qc.h(q); basis_ops.append(('Y',q))
        elif ch=='Z':
            basis_ops.append(('Z',q))
    # Parity to target
    target = qubits[-1]
    for q in qubits[:-1]:
        qc.cx(q, target)
    # RZ on target: e^{-i angle Z} needs RZ(2*angle)
    qc.rz(2*angle, target)
    # Uncompute parity
    for q in qubits[:-1][::-1]:
        qc.cx(q, target)
    # Undo basis
    for kind, q in basis_ops[::-1]:
        if kind=='X':
            qc.h(q)
        elif kind=='Y':
            qc.h(q); qc.s(q)
        # 'Z' → nothing
    return qc

def evolve_group_trotter(qc: QuantumCircuit, pauli_terms, theta: float):
    """
    First-order Trotter for a single group: ∏_j exp(-i * theta * c_j * P_j)
    Each term j uses angle = theta * coeff_j.
    """
    for (label, coeff) in pauli_terms:
        if abs(coeff)==0: 
            continue
        evolve_pauli_string(qc, label, theta*float(np.real(coeff)))
    return qc

# ---------- (3.5) Spin J1-J2 symmetric channels & ansatz (orientation-aware) ----------
def split_J_channels(pos, edges):
    """
    Return dict-like channel splits for spin couplings:
      - J1_h: horizontal NN edges
      - J1_v: vertical   NN edges
      - J2_dA: NNN diagonals with slope +1 (↗︎/↙︎)
      - J2_dB: NNN diagonals with slope -1 (↖︎/↘︎)
    Notes:
      * For Lieb geometry, some 'L-shaped' length-2 paths exist; we do not include them in J2.
    """
    NN = sorted({_sort_edge(*e) for e in edges})
    NNN, _ = find_NNN_pairs(edges)

    J1_h, J1_v, J2_dA, J2_dB = set(), set(), set(), set()
    for (i, j) in NN:
        (xi, yi), (xj, yj) = pos[i], pos[j]
        if yi == yj:
            J1_h.add((i, j))
        else:
            J1_v.add((i, j))

    for (i, j) in NNN:
        (xi, yi), (xj, yj) = pos[i], pos[j]
        dx, dy = (xj - xi), (yj - yi)
        if abs(dx) == abs(dy) and dy != 0:
            slope = 1 if dy * dx > 0 else -1  # +1: ↗︎/↙︎,  -1: ↖︎/↘︎
            if slope == +1:
                J2_dA.add((i, j))
            else:
                J2_dB.add((i, j))
        # else: ignore (non-diagonal two-step)

    return sorted(J1_h), sorted(J1_v), sorted(J2_dA), sorted(J2_dB)


#######################################
#      Build Ansatz (seokhun ver)     #
#######################################

# ---------- Helper: Build singlet initialization circuit ----------
def build_singlet_init(n, pairs):
    """
    Build initialization circuit with singlet pairs.

    Parameters:
    -----------
    n : int
        Number of qubits
    pairs : list of tuples
        List of qubit pairs to initialize as singlets: [(i,j), ...]

    Returns:
    --------
    QuantumCircuit with singlet initialization
    """
    def _prep_singlet_subcircuit():
        """2큐빗 singlet 준비 서킷: (|01> - |10>)/√2"""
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


# ---------- Ansatz (Parametric part only) ----------
def build_ansatz(
    p_layers, # = depth
    n, # = num of qubits
    nn_edges, # = list of NN edges
    nnn_edges, # = list of NNN edges
    mixer_layers,          # [[...], [...], ...]
    pairs=None,           # [(i,j), ...] — singlet (optional, for compatibility)
    return_init=False,    # If True, return (parametric_circuit, init_circuit)
    initialization=True,  # If True, include initialization circuit; if False, skip it
):
    """
    파라메트릭 회로만 구축 (초기화 회로는 별도)

    Parameters:
    -----------
    p_layers : int
        Ansatz depth (number of layers)
    n : int
        Number of qubits
    nn_edges : list
        Nearest-neighbor edges
    nnn_edges : list
        Next-nearest-neighbor edges
    mixer_layers : list
        Mixer layer configuration
    pairs : list, optional
        Singlet pairs for initialization (only used if return_init=True)
    return_init : bool
        If True, return (parametric_circuit, init_circuit) tuple
        If False, return only parametric_circuit (default)
    initialization : bool
        If True, include singlet initialization circuit (default)
        If False, return empty initialization circuit

    Returns:
    --------
    QuantumCircuit (parametric only) or tuple (parametric, init)
    """
    def mixer_edges_for_layer(layer_index):
        """해당 레이어에서 사용할 mixer 에지 집합 리턴"""
        if not mixer_layers: return []
        first = mixer_layers[0]
        if isinstance(first, tuple):  return mixer_layers
        elif isinstance(first, list): return mixer_layers[layer_index % len(mixer_layers)]
        else: raise ValueError("mixer_layers 형식 오류")

    # ---- Heisenberg pair gate ----
    def heis_pair(qc, theta, i, j):
        """한 쌍(i,j)에 RXX/YY/ZZ(2θ) 적용: XX+YY+ZZ의 Trotter식 한 블록"""
        qc.rxx(2*theta, i, j); qc.ryy(2*theta, i, j); qc.rzz(2*theta, i, j)

    # ---- Parametric Body ----
    # Calculate number of parameters:
    # - First layer (p=0): no mixer, only NN + NNN
    # - Other layers (p>0): mixer + NN + NNN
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
        # Only build initialization circuit if initialization=True
        if initialization:
            init = build_singlet_init(n, pairs)
        else:
            init = QuantumCircuit(n, name="Init(empty)")
        return qc, init
    else:
        return qc


#######################################
#      Build Ansatz (original ver)     #
#######################################
class SpinJ1J2SymAnsatz:
    """
    Spin-only variational ansatz that respects basic lattice symmetries while
    increasing expressibility vs a single-θ block:
      Per round:  [J1_h(θ_h)] → [J1_v(θ_v)] → [J2_dA(θ_a)] → [J2_dB(θ_b)]
    Each block implements ∏ exp(-i θ * (J/4) * (XX+YY+ZZ)) over its channel pairs.
    """
    def __init__(self, pos, edges, J1=1.0, J2=0.0, reps=2):
        self.pos, self.edges = pos, edges
        self.reps = int(reps)
        sites = sorted(pos.keys())
        self.n_qubits = len(sites)
        self.site_index = {i: k for k, i in enumerate(sites)}
        self.J1, self.J2 = float(J1), float(J2)

        # split channels
        self.J1_h, self.J1_v, self.J2_dA, self.J2_dB = split_J_channels(pos, edges)

        # prebuild Pauli-term lists
        def twoq_label(i_site, j_site, axis):
            n = len(sites)
            s = ['I'] * n
            a = self.site_index[i_site]; b = self.site_index[j_site]
            s[n-1-a] = axis; s[n-1-b] = axis
            return ''.join(s)

        self.groups = {
            "J1_h":  [(twoq_label(i, j, ax), self.J1/4) for (i, j) in self.J1_h  for ax in 'XYZ'],
            "J1_v":  [(twoq_label(i, j, ax), self.J1/4) for (i, j) in self.J1_v  for ax in 'XYZ'],
            "J2_dA": [(twoq_label(i, j, ax), self.J2/4) for (i, j) in self.J2_dA for ax in 'XYZ'],
            "J2_dB": [(twoq_label(i, j, ax), self.J2/4) for (i, j) in self.J2_dB for ax in 'XYZ'],
        }
        self.order = [k for k in ["J1_h", "J1_v", "J2_dA", "J2_dB"] if len(self.groups[k]) > 0]

    def num_parameters(self):
        return self.reps * len(self.order)

    def build(self, thetas):
        thetas = np.asarray(thetas, float)
        if len(thetas) != self.num_parameters():
            raise ValueError(f"theta length {len(thetas)} != expected {self.num_parameters()}")
        qc = QuantumCircuit(self.n_qubits, name="SpinJ1J2Sym")
        idx = 0
        for _ in range(self.reps):
            for key in self.order:
                theta = float(thetas[idx]); idx += 1
                evolve_group_trotter(qc, self.groups[key], theta)
        return qc

    # flags used by state_from_ansatz(use_seed='auto')
    @property
    def spin_only_flag(self): return True
    @property
    def fermion_only_flag(self): return False


# --- 추가: 에너지 기대값 전처리/평가 유틸 ---
def prep_expval(H: SparsePauliOp):
    """H를 한 번만 파싱해서 재사용 가능하도록 준비."""
    pauli_list = [Pauli(lbl) for lbl in H.paulis.to_labels()]
    coeffs = np.asarray(H.coeffs, dtype=complex)
    return pauli_list, coeffs

def expval_from_prepared(state: Statevector, prepared):
    pauli_list, coeffs = prepared
    # 벡터화 이득을 위해 파울리 루프만 남기고, Pauli 생성은 제거
    val = 0.0 + 0.0j
    for P, c in zip(pauli_list, coeffs):
        val += c * state.expectation_value(P)
    return float(np.real(val))



# ---- Expectation value of SparsePauliOp on a statevector ----
def expectation_sparse(state: Statevector, H: SparsePauliOp) -> float:
    """
    <psi|H|psi> for SparsePauliOp H. Uses Pauli term-by-term expectation.
    """
    paulis = H.paulis.to_labels()
    coeffs = H.coeffs
    val = 0.0 + 0.0j
    for lbl, c in zip(paulis, coeffs):
        val += c * state.expectation_value(Pauli(lbl))
    return float(np.real(val))

# ---- Overlap with previously found eigenstates (for VQD deflation) ----
def overlaps_squared(sv: Statevector, prev_states: List[Statevector]) -> List[float]:
    """
    Compute |<phi_r|psi>|^2 for each previous state phi_r in prev_states.
    """
    vals = []
    psi = sv.data
    for phi in prev_states:
        amp = np.vdot(phi.data, psi)   # <phi|psi>
        vals.append(float(np.abs(amp)**2))
    return vals

# ---------- 2-pair weighted initial seed --------------
def build_pair_seed_circuit(pos, pairs=None, base='neel', phi=np.pi/2):
    """
    Construct a spin-only seed circuit on 1 qubit/site using simple Heisenberg pair entanglers.
    """
    n_sites = len(pos)
    qc = QuantumCircuit(n_sites, name="pair_seed")

    if base == 'neel':
        if len(pos) == 8:  # L=1 case
            # explicit checkerboard pattern for Lieb L=1
            down_sites = [1, 3, 4, 6]   # indices you want as ↓
            for q in down_sites:
                qc.x(q)
        else:
            # fallback: old pattern for general lattices
            for q in sorted(pos.keys())[::2]:
                qc.x(q)


    # default pair grouping for L=1
    if pairs is None:
        pairs = [(0,1), (2,4), (3,5), (6,7)]

    # site index mapping
    sites_sorted = sorted(pos.keys())
    site_index = {s: k for k, s in enumerate(sites_sorted)}

    def apply_pair(i_site, j_site, angle):
        a = site_index[i_site]
        b = site_index[j_site]
        for ax in 'XYZ':
            lbl = _pauli_label_twoq(n_sites, a, b, ax)
            evolve_pauli_string(qc, lbl, angle/4.0)

    # apply to each pair
    for (i, j) in pairs:
        apply_pair(i, j, phi)

    return qc


def custom_vbs_pairing(name: str):
    """
    Lieb lattice의 기하학적 구조를 고려하여 VBS 페어링을 직접 지정하는 함수.
    
    Args:
        name (str): 격자의 이름 ('L=1', 'L=2', 'L=4')
        
    Returns:
        list: 페어링된 스핀 (i, j) 쌍의 리스트
    """
    if name == 'L=1':
        pairs = [(0, 1), (2, 4), (3, 5), (6, 7)]
        print(f"L=1 Custom Pairing: {pairs}")
        return pairs
        
    elif name == 'L=2':
        # 중앙의 '6'번 스핀만 남기고 모두 페어링
        pairs = [(0, 1), (2, 3), (4, 7), (5, 8), (9, 10), (11, 12)]
        print(f"L=2 Custom Pairing: {pairs} (unpaired: 6)")
        return pairs

    elif name == 'L=4':
        # 중앙의 '10'번 스핀을 중심으로 페어링
        pairs = [
            (0, 1), (2, 3), (4,7), (5,8), (6, 10), (12, 15),
            (13, 16), (17, 18), (19, 20)
        ]
        print(f"L=4 Custom Pairing: {pairs} (unpaired: 10 and others)")
        return pairs
        
    else:
        # 정의되지 않은 격자에 대한 예외 처리
        raise ValueError(f"'{name}'에 대한 custom pairing 규칙이 정의되지 않았습니다.")

def build_vbs_singlet_seed_circuit(pos, edges, name=None):
    """
    Create VBS (Valence Bond Solid) singlet seed circuit.

    Pairs sites into spin singlets: |ψ⟩ = (|01⟩ - |10⟩)/√2

    This provides:
    - S=0 for each pair (total spin zero)
    - ⟨S_i·S_j⟩ = -3/4 (optimal AFM correlation)

    Parameters:
    -----------
    pos : dict
        Site positions {site_id: (x, y)}
    edges : list
        Nearest-neighbor edges [(i, j), ...]
    name : str, optional
        Lattice name ('L=1', 'L=2', 'L=4'). If None, inferred from size.

    Returns:
    --------
    QuantumCircuit with VBS singlet state
    """
    n_sites = len(pos)
    qc = QuantumCircuit(n_sites, name="vbs_singlet")

    # Infer lattice name if not provided
    if name is None:
        if n_sites == 8: 
            name = 'L=1'
        elif n_sites == 13: 
            name = 'L=2'
        elif n_sites == 21: 
            name = 'L=4'
        else:
            raise ValueError(f"Cannot infer lattice name for {n_sites} sites")
    
    # Find pairs using custom matching
    pairs = custom_vbs_pairing(name)
    
    # Create singlet for each pair: |ψ⟩ = (|01⟩ - |10⟩)/√2
    # This is a Bell state with phase correction
    for i, j in pairs:
        qc.h(i)       # |0⟩ → (|0⟩+|1⟩)/√2
        qc.cx(i, j)   # (|00⟩+|11⟩)/√2 (Bell state)
        qc.x(j)       # (|01⟩+|10⟩)/√2
        qc.z(i)       # (|01⟩-|10⟩)/√2 (singlet!)

    return qc


def _pauli_label_twoq(n_sites: int, i_site: int, j_site: int, axis: str) -> str:
    """
    Return little-endian Pauli label with 'axis' on sites i,j.
    Sites assumed to map to qubits 0..n_sites-1 in ascending order.
    """
    s = ['I']*n_sites
    s[n_sites-1-i_site] = axis
    s[n_sites-1-j_site] = axis
    return ''.join(s)

def SdotS_operator(pos, i, j, coeff: float = 1.0) -> SparsePauliOp:
    sites = sorted(pos.keys())
    n = len(sites)
    if i == j:
        # S_i·S_i = 3/4 * I  (spin-1/2)
        return SparsePauliOp.from_list([('I'*n, coeff * 0.75)])
    site_index = {s: k for k, s in enumerate(sites)}
    a = site_index[i]; b = site_index[j]
    terms = []
    for ax in 'XYZ':
        lbl = _pauli_label_twoq(n, a, b, ax)
        terms.append((lbl, coeff*0.25))
    return SparsePauliOp.from_list(terms)

# === # 

_SEED_CACHE = {}

def _seed_key(ansatz):
    if getattr(ansatz, 'spin_only_flag', False):
        return ('spin', tuple(sorted(ansatz.pos.items())))
    if getattr(ansatz, 'fermion_only_flag', False):
        return ('fermion', tuple(sorted(ansatz.pos.items())))
    return None

def get_seed_circuit(ansatz):
    key = _seed_key(ansatz)
    if key in _SEED_CACHE:
        return _SEED_CACHE[key]

    if getattr(ansatz, 'spin_only_flag', False):
        seed = build_vbs_singlet_seed_circuit(ansatz.pos, ansatz.edges)

    elif getattr(ansatz, 'fermion_only_flag', False):
        raise NotImplementedError("Fermionic seed not implemented yet.")
    
    else:
        seed = QuantumCircuit(ansatz.n_qubits)

    _SEED_CACHE[key] = seed
    return seed

# ---- Build state from ansatz parameters ----
def state_from_ansatz(ansatz, thetas):
    circ = ansatz.build(thetas)
    seed = get_seed_circuit(ansatz)
    if seed.num_qubits != circ.num_qubits:
        raise ValueError("Seed qubit mismatch")
    full = seed.compose(circ)
    return Statevector.from_label('0'*full.num_qubits).evolve(full)

# === # 

def vqd_solve(ansatz,
              H: SparsePauliOp,
              k_levels: int = 3,
              init_theta: np.ndarray = None,
              beta: float = 5.0,
              maxiter: int = 200,
              method: str = "COBYLA",
              verbose: bool = True):
    """
    Variational Quantum Deflation (VQD).
    Cost_m(θ) = <ψ(θ)|H|ψ(θ)> + beta * Σ_{r<m} |<ψ(θ)|φ_r>|^2
    Returns dict with energies, states, params, histories.
    """
    npar = ansatz.num_parameters()
    if init_theta is None:
        init_theta = np.zeros(npar, dtype=float)

    prepared = prep_expval(H)

    results = {
        "energies": [],
        "states": [],
        "params": [],
        "hist": []
    }

    prev_states = []

    for m in range(k_levels):
        hist = {"cost": [], "E": [], "overlaps": []}

        def cost_fn(theta):
            sv = state_from_ansatz(ansatz, np.asarray(theta, float))
            E  = expval_from_prepared(sv, prepared)   # ★ 변경
            ovs = overlaps_squared(sv, prev_states)
            return E + beta * sum(ovs)

        x0 = init_theta.copy()
        opt = minimize(cost_fn, x0, method=method,
                       options={"maxiter": maxiter, "disp": False})

        theta_opt = np.asarray(opt.x, dtype=float)
        sv_opt = state_from_ansatz(ansatz, theta_opt)
        E_opt  = expval_from_prepared(sv_opt, prepared)

        results["energies"].append(E_opt)
        results["states"].append(sv_opt)
        results["params"].append(theta_opt)
        results["hist"].append(hist)

        prev_states.append(sv_opt)   # deflation anchor

        if verbose:
            print(f"[VQD] level {m}: E = {E_opt:.8f}, iters={len(hist['cost'])}")

        # warm-start next level
        init_theta = theta_opt.copy()

    return results

# ---- VQD with multi-start restarts and monotonicity safeguard ----
def vqd_solve_restarts(ansatz,
                       H: SparsePauliOp,
                       k_levels: int = 3,
                       beta: float = 20.0,
                       maxiter: int = 400,
                       method: str = "Nelder-Mead",
                       n_restarts: int = 8,
                       verbose: bool = True,
                       use_multithreading: bool = False):
    prepared = prep_expval(H)
    """
    VQD with multi-start per level + monotonicity enforcement.

    Args:
        use_multithreading: If True, run restart optimizations in parallel using ThreadPoolExecutor.
                          Default False for backwards compatibility.

    Changes vs previous version:
      - Use a local penalty beta_current (start at beta and escalate on demand)
      - Enforce non-decreasing energy levels by increasing beta when E_m < E_{m-1}
      - Final post-sort of (energies, states, params, hist) to guarantee E0 ≤ E1 ≤ E2
      - Added multithreading support for restart optimizations

    Note: This keeps deflation anchors (prev_states) per iteration; post-sort only
    reorders the returned arrays for convenience of downstream use.
    """
    params_per = ansatz.num_parameters()
    prev_states = []
    results = {"energies": [], "states": [], "params": [], "hist": []}

    def one_opt(x0, beta_current):
        hist = {"cost": [], "E": [], "overlaps": []}
        pbar = tqdm(total=maxiter, desc="opt steps", leave=True)
        def cost_fn(theta):
            sv = state_from_ansatz(ansatz, np.asarray(theta, float))
            E  = expval_from_prepared(sv, prepared)  # ★ 변경
            ovs = overlaps_squared(sv, prev_states)
            val = E + beta_current * sum(ovs)
            hist["cost"].append(val); hist["E"].append(E); hist["overlaps"].append(ovs)
            pbar.update(1)
            return val

        opt = minimize(cost_fn, x0, method=method, options={"maxiter": maxiter, "disp": False})
        theta_opt = np.asarray(opt.x, float)
        sv_opt = state_from_ansatz(ansatz, theta_opt)
        E_opt  = expval_from_prepared(sv_opt, prepared)
        return E_opt, sv_opt, theta_opt, hist

    def run_trials_parallel(beta_current, n_trials):
        """Helper function to run optimization trials in parallel or serial"""
        if use_multithreading:
            with ThreadPoolExecutor(max_workers=min(n_trials, 8)) as executor:
                # Submit all optimization tasks
                futures = []
                for _ in range(n_trials):
                    x0 = np.random.uniform(-0.25, 0.25, size=params_per)
                    future = executor.submit(one_opt, x0, beta_current)
                    futures.append(future)
                
                # Collect results
                trials = []
                for future in futures:
                    trials.append(future.result())
        else:
            # Serial execution (original behavior)
            trials = []
            for _ in range(n_trials):
                x0 = np.random.uniform(-0.25, 0.25, size=params_per)
                trials.append(one_opt(x0, beta_current))
        
        return trials

    for m in range(k_levels):
        # initial trials with base beta
        beta_current = float(beta)
        trials = run_trials_parallel(beta_current, n_restarts)
        trials.sort(key=lambda t: t[0])
        E_opt, sv_opt, theta_opt, hist = trials[0]

        # If this level's energy is below the previous, escalate penalty and retry a few times
        attempts = 0
        tol = 1e-8
        while m > 0 and E_opt < results["energies"][-1] - tol and attempts < 3:
            beta_current *= 2.0
            trials = run_trials_parallel(beta_current, n_restarts)
            trials.sort(key=lambda t: t[0])
            E_opt, sv_opt, theta_opt, hist = trials[0]
            attempts += 1

        results["energies"].append(E_opt)
        results["states"].append(sv_opt)
        results["params"].append(theta_opt)
        results["hist"].append(hist)
        prev_states.append(sv_opt)

        if verbose:
            if m > 0 and E_opt < results["energies"][-2] - tol:
                print(f"[VQD*] level {m}: E = {E_opt:.8f} (best of {n_restarts} starts)  [warn: still < level {m-1} after {attempts} escalations]")
            else:
                print(f"[VQD*] level {m}: E = {E_opt:.8f} (best of {n_restarts} starts)")

    # Final ordering by energy so downstream uses (E0,E1,E2) in ascending order
    order = np.argsort(results["energies"])
    results["energies"] = [results["energies"][i] for i in order]
    results["states"]   = [results["states"][i]   for i in order]
    results["params"]   = [results["params"][i]   for i in order]
    results["hist"]     = [results["hist"][i]     for i in order]

    return results

def vqd_auto(ansatz, H, k_levels=3, *,
             spin_defaults=(dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=6),
                            dict(beta=30.0, maxiter=500, method="Nelder-Mead")),
             fermion_defaults=(dict(beta=8.0,  maxiter=300, method="Nelder-Mead", n_restarts=8),
                               dict(beta=8.0,  maxiter=300, method="Nelder-Mead")),
             use_restarts=True, verbose=True, use_multithreading=False):
    """
    편의 래퍼:
      - spin-only ansatz  → spin_defaults (restarts / single-start 설정)
      - fermion-only ansatz → fermion_defaults
    use_restarts=False 로 두면 단일 시작 VQD(vqd_solve)로 동작.
    """
    is_spin    = getattr(ansatz, 'spin_only_flag', False) and not getattr(ansatz, 'fermion_only_flag', False)
    is_fermion = getattr(ansatz, 'fermion_only_flag', False) and not getattr(ansatz, 'spin_only_flag', False)

    print(f"VQD auto-detected ansatz type: {'spin-only' if is_spin else ('fermion-only' if is_fermion else 'mixed/unknown')}")

    if use_restarts:
        print("=== VQD with restarts ===")
        print(f"n_restarts = {(spin_defaults[0] if is_spin else fermion_defaults[0])['n_restarts']}")
        if use_multithreading:
            print("Multithreading enabled for restart optimization")
        kwargs = (spin_defaults[0] if is_spin else fermion_defaults[0])
        return vqd_solve_restarts(ansatz, H, k_levels=k_levels, verbose=verbose, 
                                use_multithreading=use_multithreading, **kwargs)
    else:
        print("=== VQD single start ===")
        kwargs = (spin_defaults[1] if is_spin else fermion_defaults[1])
        return vqd_solve(ansatz, H, k_levels=k_levels, verbose=verbose, **kwargs)


def continuation_scan_J2(pos, edges, J1=1.0, J2_grid=np.linspace(0,0.6,13), reps=2,
                         beta=30.0, maxiter=400, n_restarts=4, method="Nelder-Mead",
                         k_levels=3, verbose=False):
    """
    J2 연속 스캔(웜스타트):
      - 첫 J2는 평소대로 restarts
      - 그 다음 J2는 이전 θ를 warm-start로 한 번 빠르게 예열 후 restarts
    반환: [(J2, res_dict), ...]
    """
    results = []
    prev_theta = None

    for j2 in J2_grid:
        ans = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=j2, reps=reps)
        Hs, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=j2)

        if prev_theta is None:
            res = vqd_solve_restarts(ans, Hs, k_levels=k_levels, beta=beta, maxiter=maxiter,
                                     method=method, n_restarts=n_restarts, verbose=verbose)
        else:
            # quick warm-start refinement
            _ = vqd_solve(ans, Hs, k_levels=k_levels, init_theta=prev_theta,
                          beta=beta, maxiter=maxiter//2, method=method, verbose=False)
            # full restarts
            res = vqd_solve_restarts(ans, Hs, k_levels=k_levels, beta=beta, maxiter=maxiter,
                                     method=method, n_restarts=n_restarts, verbose=verbose)

        prev_theta = res["params"][0].copy()
        results.append((j2, res))
    return results


#################################
#  Convergence plotting helpers #
#################################

def plot_vqd_iteration_convergence(res, title=None):
    """Plot per-level energy and cost vs iteration to show convergence."""
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
    for m, hist in enumerate(res["hist"]):
        E = np.asarray(hist["E"], float)
        C = np.asarray(hist["cost"], float)
        axs[0].plot(E, label=f"level {m}")
        axs[1].plot(C, label=f"level {m}")
    axs[0].set_title("Energy vs iteration"); axs[0].set_xlabel("iter"); axs[0].set_ylabel("E")
    axs[1].set_title("Cost vs iteration");   axs[1].set_xlabel("iter"); axs[1].set_ylabel("E + β·overlaps")
    for ax in axs: ax.legend()
    if title: fig.suptitle(title)
    plt.tight_layout(); plt.show()

def sweep_depth_energy(build_ansatz_fn, build_H_fn, reps_list, *,
                       k_levels=3, beta=30.0, maxiter=400, method="Nelder-Mead",
                       n_restarts=8, title=None, reuse: Dict[int, Dict]=None):
    """
    Vary ansatz depth (reps) and plot E0, E1, ..., up to k_levels-1.
    `build_ansatz_fn(p)` must return an ansatz with reps=p.
    `build_H_fn()` must return the Hamiltonian (SparsePauliOp).
    If `reuse` is provided (dict mapping `p` → VQD result dict), those entries are reused
    without re-optimizing, avoiding duplicate work.
    """
    if reuse is None:
        reuse = {}
    E_levels = [[] for _ in range(k_levels)]
    for p in reps_list:
        if p in reuse:
            res = reuse[p]
        else:
            ans = build_ansatz_fn(p)
            H   = build_H_fn()
            res = vqd_solve_restarts(ans, H, k_levels=k_levels, beta=beta,
                                     maxiter=maxiter, method=method,
                                     n_restarts=n_restarts, verbose=False)
        for m in range(k_levels):
            E_levels[m].append(float(res["energies"][m]))
    # plot
    plt.figure(figsize=(6,3.5))
    for m, Em in enumerate(E_levels):
        plt.plot(reps_list, Em, '-o', label=f"E{m}")
    plt.xlabel("reps (ansatz depth)"); plt.ylabel("Energy")
    if title: plt.title(title)
    plt.legend(); plt.tight_layout(); plt.show()
    return E_levels

# --- Convenience wrapper for convergence and depth sweep, reusing current result ---
def report_convergence_and_depth(name: str,
                                 res_at_reps: Dict,
                                 build_ansatz_fn,
                                 build_H_fn,
                                 reps_list,
                                 *,
                                 k_levels: int,
                                 sweep_kwargs: Dict):
    """
    Use an already-optimized VQD result `res_at_reps` (with iteration histories)
    to (i) plot iteration-wise convergence and (ii) run a depth sweep while reusing
    the entry at the current reps (to avoid recomputation).
    """
    # (i) iteration/cost convergence from the given result
    plot_vqd_iteration_convergence(res_at_reps, title=f"{name}: iteration convergence")

    # (ii) depth sweep — allow caller to pass `reuse` inside sweep_kwargs
    reuse_kw = sweep_kwargs.pop("reuse", None)
    sweep_depth_energy(
        build_ansatz_fn, build_H_fn, reps_list,
        k_levels=k_levels, title=f"{name}: Energies vs ansatz depth",
        reuse=reuse_kw, **sweep_kwargs
    )

#######################################
# Spin correlation / structure factor #
#######################################

_SDOTS_CACHE = {}   # key: (tuple(sorted(pos.items())), (i,j)) → (pauli_list, coeffs)

def _prep_SdotS_prepared(pos, i, j):
    key = (tuple(sorted(pos.items())), tuple(sorted((i, j))))
    if key in _SDOTS_CACHE:
        return _SDOTS_CACHE[key]
    H = SdotS_operator(pos, i, j, coeff=1.0)
    prepared = prep_expval(H)
    _SDOTS_CACHE[key] = prepared
    return prepared

def measure_SdotS_pairs(state, pos, pairs):
    out = {}
    for (i,j) in pairs:
        prepared = _prep_SdotS_prepared(pos, i, j)
        out[(i,j)] = expval_from_prepared(state, prepared)
    return out

def spin_structure_factor(state, pos, qvec):
    sites = sorted(pos.keys()); N = len(sites)
    cache_ev = {}
    val = 0.0
    for a in sites:
        for b in sites:
            key = (a,b) if a<=b else (b,a)
            if key not in cache_ev:
                prepared = _prep_SdotS_prepared(pos, key[0], key[1])
                cache_ev[key] = expval_from_prepared(state, prepared)
            ev = cache_ev[key]
            ra = np.array(pos[a]); rb = np.array(pos[b])
            phase = np.exp(1j * np.dot(qvec, (ra - rb)))
            val += phase * ev
    return float(np.real(val)/N)

#########################################
# Exact Diagonalization helpers #
#########################################


def ED_energy(H):
    """
    Return exact diagonalization energies(vals) and eigenvectors(vecs) of H.
    """
    vals, vecs = np.linalg.eigh(H.to_matrix())                              # 완전 대각화(ED)
    e0 = vals.min()  
    mask = np.isclose(vals, e0, atol=1e-9)                                  # 바닥 에너지 동일성
    G0 = vecs[:, mask]                                                       # 바닥 부공간 벡터들
    kdeg0 = G0.shape[1] if G0.ndim > 1 else 1                                  # 축퇴도 k
    print(f"E0_exact = {e0:.6f}  (ground degeneracy k={kdeg0})")          # 정확 에너지 로깅
    
    vals = vals[~mask]
    vecs = vecs[:, ~mask]
    e1 = vals.min()
    mask = np.isclose(vals, e1, atol=1e-9)
    G1 = vecs[:, mask]
    kdeg1 = np.sum(mask) if mask.ndim == 1 else mask.shape[1]
    print(f"E1_exact = {e1:.6f}  (1st excited degeneracy k={kdeg1})")  # 1차 여기자 에너지 로

    vals = vals[~mask]
    vecs = vecs[:, ~mask]
    e2 = vals.min()
    mask = np.isclose(vals, e2, atol=1e-9)
    G2 = vecs[:, mask]
    kdeg2 = np.sum(mask) if mask.ndim == 1 else mask.shape[1]
    print(f"E2_exact = {e2:.6f}  (2nd excited degeneracy k={kdeg2})")  # 2차 여기자 에너지 로깅

    return {
        "energies": [e0, e1, e2],
        "states": [G0, G1, G2],
    }                        # 나중 플롯용 저장



#########################################################
# Demo wrappers for J1–J2 spin model on Lieb lattices
#########################################################



# ===== Demo wrapper (no auto-exec): L=1 spin J1–J2 energies + convergence =====
def demo_spin_L1(J1=1.0, J2=0.3, reps=2):
    ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=J1, J2=J2, reps=reps)
    H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=J1, J2=J2)
    res  = vqd_auto(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=10),
            dict(beta=30.0, maxiter=500, method="Nelder-Mead")
        )
    )
    print("Energies:", res["energies"])
    gs = res["states"][0]
    Sq = spin_structure_factor(gs, pos1, qvec=(np.pi, np.pi))
    print("S(q=pi,pi) =", Sq)
    pairs = [(0,1), (2,4), (3,5), (6,7), (1,3), (4,6)]
    sdots = measure_SdotS_pairs(gs, pos1, pairs)
    print(sdots)
    current_reps_spin = ans_spin.reps
    report_convergence_and_depth(
        name="J1–J2 (L=1)",
        res_at_reps=res,
        build_ansatz_fn=lambda p: SpinJ1J2SymAnsatz(pos1, E1, J1=J1, J2=J2, reps=p),
        build_H_fn=lambda: H_spin,
        reps_list=[1,2,3,4],
        k_levels=3,
        sweep_kwargs=dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6, reuse={current_reps_spin: res})
    )
    return res

def demo_spin_L2(J1=1.0, J2=0.30, reps=2):
    ans_spin = SpinJ1J2SymAnsatz(pos2, E2, J1=J1, J2=J2, reps=reps)
    H_spin, meta = build_J1J2_spin_pauli(pos2, E2, J1=J1, J2=J2)
    res  = vqd_auto(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6),   # ⬅
            dict(beta=30.0, maxiter=400, method="Nelder-Mead")
        )
    )
    print("Energies (L=2 spin):", res["energies"])
    gs = res["states"][0]
    Sq = spin_structure_factor(gs, pos2, qvec=(np.pi, np.pi))
    print("S(q=pi,pi) [L=2 spin] =", Sq)
    # --- Print all NN and NNN spin correlations (ordered) ---
    nn_pairs  = list(meta["NN"])
    nnn_pairs = list(meta["NNN"])  # diagonal NNN used in our J2
    nn_pairs.sort()
    nnn_pairs.sort()
    sd_nn   = measure_SdotS_pairs(gs, pos2, nn_pairs)
    sd_nnn  = measure_SdotS_pairs(gs, pos2, nnn_pairs)
    print("NN  ⟨S·S⟩ (L=2):", {p: sd_nn[p] for p in nn_pairs})
    print("NNN ⟨S·S⟩ (L=2, diagonal):", {p: sd_nnn[p] for p in nnn_pairs})

    current_reps = ans_spin.reps
    report_convergence_and_depth(
        name="J1–J2 (L=2)",
        res_at_reps=res,
        build_ansatz_fn=lambda p: SpinJ1J2SymAnsatz(pos2, E2, J1=J1, J2=J2, reps=p),
        build_H_fn=lambda: H_spin,
        reps_list=[1,2,3,4],
        k_levels=3,
        sweep_kwargs=dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6, reuse={current_reps: res})
    )
    return res

def demo_spin_L4(J1=1.0, J2=0.30, reps=2):
    ans_spin = SpinJ1J2SymAnsatz(pos4, E4, J1=J1, J2=J2, reps=reps)
    H_spin, meta = build_J1J2_spin_pauli(pos4, E4, J1=J1, J2=J2)
    res  = vqd_auto(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=300, method="Nelder-Mead", n_restarts=4),   # ⬅
            dict(beta=30.0, maxiter=300, method="Nelder-Mead")
        )
    )
    print("Energies (L=4 spin):", res["energies"])
    gs = res["states"][0]
    Sq = spin_structure_factor(gs, pos4, qvec=(np.pi, np.pi))
    print("S(q=pi,pi) [L=4 spin] =", Sq)
    # --- Print all NN and NNN spin correlations (ordered) ---
    nn_pairs  = list(meta["NN"])
    nnn_pairs = list(meta["NNN"])  # diagonal NNN used in our J2
    nn_pairs.sort()
    nnn_pairs.sort()
    sd_nn   = measure_SdotS_pairs(gs, pos4, nn_pairs)
    sd_nnn  = measure_SdotS_pairs(gs, pos4, nnn_pairs)
    print("NN  ⟨S·S⟩ (L=4):", {p: sd_nn[p] for p in nn_pairs})
    print("NNN ⟨S·S⟩ (L=4, diagonal):", {p: sd_nnn[p] for p in nnn_pairs})

    current_reps = ans_spin.reps
    report_convergence_and_depth(
        name="J1–J2 (L=4)",
        res_at_reps=res,
        build_ansatz_fn=lambda p: SpinJ1J2SymAnsatz(pos4, E4, J1=J1, J2=J2, reps=p),
        build_H_fn=lambda: H_spin,
        reps_list=[1,2,3,4],
        k_levels=3,
        sweep_kwargs=dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6, reuse={current_reps: res})
    )
    return res


# (Optional) Small exact diagonalization for small Pauli Hamiltonians
def exact_eigs_sparse_pauli(H: SparsePauliOp, max_qubits: int = 12):
    """Return sorted eigenvalues of H (dense ED). Guarded to avoid huge matrices."""
    n = H.num_qubits
    if n > max_qubits:
        raise ValueError(f"ED aborted: {n} qubits exceeds safe limit {max_qubits}.")
    M = H.to_matrix()
    w = np.linalg.eigvalsh(M)
    return np.sort(np.real(w))

# === #

# ==== (A) Spin-only J1–J2 scan helper ====
def run_spin_scan(pos, edges, J1=1.0, J2_list=None, reps=2,
                  beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead",
                  q_points=((np.pi,np.pi),(np.pi,0.0),(0.0,np.pi))):
    if J2_list is None:
        J2_list = np.linspace(0.0, 0.6, 13)  # 0..0.6, 13 points
    out = {
        "J2": [], "E0": [], "E1": [], "E2": [],
        "Sq": {q: [] for q in q_points}
    }
    for J2 in J2_list:
        ans = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=reps)
        Hs, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
        res = vqd_solve_restarts(ans, Hs, k_levels=3,
                                 beta=beta, maxiter=maxiter,
                                 method=method, n_restarts=n_restarts, verbose=False)
        E0,E1,E2 = res["energies"][:3]
        gs = res["states"][0]
        out["J2"].append(float(J2))
        out["E0"].append(float(E0)); out["E1"].append(float(E1)); out["E2"].append(float(E2))
        for q in q_points:
            out["Sq"][q].append(float(spin_structure_factor(gs, pos, q)))
    return out

def plot_spin_scan(scan):
    J2 = np.array(scan["J2"])
    plt.figure(figsize=(11,4))
    plt.subplot(1,2,1)
    plt.plot(J2, scan["E0"], '-o', label='E0'); plt.plot(J2, scan["E1"], '-o', label='E1'); plt.plot(J2, scan["E2"], '-o', label='E2')
    plt.xlabel("J2"); plt.ylabel("Energy"); plt.title("VQD energies vs J2"); plt.legend()
    plt.subplot(1,2,2)
    for q,vals in scan["Sq"].items():
        plt.plot(J2, vals, '-o', label=f"S{q}")
    plt.xlabel("J2"); plt.ylabel("S(q)"); plt.title("Spin structure factors"); plt.legend()
    plt.tight_layout(); plt.show()

# === # 

# ---- Phase-indicator helpers ----
def analyze_spin_scan(scan, pos):
    """
    Analyze a spin-only J2 sweep without recomputing S(q):
      - uses scan["Sq"] that was already stored by run_spin_scan
      - returns ΔS = S_stripe - S_neel, gap = E1-E0, and crossing/min-gap info
    """
    J2 = np.array(scan["J2"], float)
    E0 = np.array(scan["E0"], float)
    E1 = np.array(scan["E1"], float)
    gap = E1 - E0

    # Use the cached structure factors in scan["Sq"]
    Spp = np.array(scan["Sq"][(np.pi, np.pi)], float)     # Néel
    Sp0 = np.array(scan["Sq"][(np.pi, 0.0)],   float)     # stripe-x
    S0p = np.array(scan["Sq"][(0.0, np.pi)],   float)     # stripe-y
    Sstripe = np.maximum(Sp0, S0p)
    dS = Sstripe - Spp

    # Find sign-change crossings of ΔS
    idx_cross = np.where(np.sign(dS[:-1]) * np.sign(dS[1:]) < 0)[0]
    J2_cross = [0.5*(J2[i] + J2[i+1]) for i in idx_cross]

    # Gap minimum
    idx_gapmin = int(np.argmin(gap))
    J2_gapmin = float(J2[idx_gapmin])

    return {
        "J2": J2, "E0": E0, "E1": E1, "gap": gap,
        "S_neel": Spp, "S_stripe": Sstripe, "DeltaS": dS,
        "J2_cross_candidates": J2_cross,
        "J2_gapmin": J2_gapmin,
        "idx_gapmin": idx_gapmin,
        "idx_cross": idx_cross
    }

def plot_phase_indicators(scan, analysis, title=None):
    """
    Plot ΔS(J2) and gap(J2) with vertical markers at the crossing candidates and gap minimum.
    """
    J2 = analysis["J2"]
    dS = analysis["DeltaS"]
    gap = analysis["gap"]
    J2_cross = analysis["J2_cross_candidates"]
    J2_gapmin = analysis["J2_gapmin"]

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))

    # ΔS
    axs[0].plot(J2, dS, '-o')
    axs[0].axhline(0.0, linewidth=1)
    for x in J2_cross:
        axs[0].axvline(x, linestyle='--', linewidth=1)
    axs[0].set_title("ΔS = S_stripe − S_Néel")
    axs[0].set_xlabel("J2"); axs[0].set_ylabel("ΔS")

    # gap
    axs[1].plot(J2, gap, '-o')
    axs[1].axvline(J2_gapmin, linestyle='--', linewidth=1)
    axs[1].set_title("Gap = E1 − E0")
    axs[1].set_xlabel("J2"); axs[1].set_ylabel("gap")

    if title:
        fig.suptitle(title)
    plt.tight_layout(); plt.show()

# === #

# Global cache to avoid recomputation across repeated runs in the notebook.
# Keyed by (name, tuple(J2_list), reps, J1, beta, maxiter, n_restarts, method)
_SPIN_SCAN_CACHE: Dict = {}

def spin_scan_continuation_cached(name: str,
                                  pos: Dict[int, Tuple[float, float]],
                                  edges: List[Tuple[int, int]],
                                  *,
                                  J1: float = 1.0,
                                  J2_list: np.ndarray = None,
                                  reps: int = 2,
                                  beta: float = 30.0,
                                  maxiter: int = 500,
                                  n_restarts: int = 8,
                                  method: str = "Nelder-Mead",
                                  q_points=((np.pi, np.pi), (np.pi, 0.0), (0.0, np.pi))):
    """
    Warm-started J2 sweep with caching.
    Uses `continuation_scan_J2` to reuse previous-theta between consecutive J2,
    and caches the whole scan so we don't recompute on subsequent calls.

    Returns (scan_dict, analysis_dict).
    """
    if J2_list is None:
        J2_list = np.linspace(0.0, 0.6, 13)
    J2_list = np.asarray(J2_list, float)
    cache_key = (name, tuple(np.round(J2_list, 12)), int(reps), float(J1),
                 float(beta), int(maxiter), int(n_restarts), method)
    if cache_key in _SPIN_SCAN_CACHE:
        return _SPIN_SCAN_CACHE[cache_key]

    # Run a warm-started sweep (does restarts per J2 internally)
    res_list = continuation_scan_J2(pos, edges,
                                    J1=J1, J2_grid=J2_list, reps=reps,
                                    beta=beta, maxiter=maxiter,
                                    n_restarts=n_restarts, method=method,
                                    k_levels=3, verbose=False)

    # Convert to compact 'scan' dict and compute S(q) only once per J2 (ground state)
    scan = {"J2": [], "E0": [], "E1": [], "E2": [], "Sq": {q: [] for q in q_points}}
    for (j2, res) in res_list:
        E0, E1, E2 = [float(e) for e in res["energies"][:3]]
        gs = res["states"][0]
        scan["J2"].append(float(j2))
        scan["E0"].append(E0); scan["E1"].append(E1); scan["E2"].append(E2)
        for q in q_points:
            scan["Sq"][q].append(float(spin_structure_factor(gs, pos, q)))

    analysis = analyze_spin_scan(scan, pos)
    _SPIN_SCAN_CACHE[cache_key] = (scan, analysis)
    return scan, analysis

# === # 

# ===== Single-lattice spin-only runner (plots + return data), for notebook cells =====
def run_spin_scan_single(name: str, pos, edges, *,
                         J1: float = 1.0,
                         J2_list = None,
                         reps: int = 2,
                         beta: float = 30.0,
                         maxiter: int = 500,
                         n_restarts: int = 8,
                         method: str = "Nelder-Mead",
                         q_points=((np.pi, np.pi), (np.pi, 0.0), (0.0, np.pi))):
    scan, analysis = spin_scan_continuation_cached(
        name, pos, edges,
        J1=J1, J2_list=J2_list, reps=reps,
        beta=beta, maxiter=maxiter,
        n_restarts=n_restarts, method=method,
        q_points=q_points
    )
    plot_spin_scan(scan)
    plot_phase_indicators(scan, analysis, title=f"{name} spin-only phase indicators")
    return scan, analysis

# === #

def run_spin_only_L1(J1=1.0, J2_list=None, reps=2, beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead"):
    return run_spin_scan_single("L=1", pos1, E1, J1=J1, J2_list=J2_list, reps=reps, beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method)

def run_spin_only_L2(J1=1.0, J2_list=None, reps=2, beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead"):
    return run_spin_scan_single("L=2", pos2, E2, J1=J1, J2_list=J2_list, reps=reps, beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method)

def run_spin_only_L4(J1=1.0, J2_list=None, reps=2, beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead"):
    return run_spin_scan_single("L=4", pos4, E4, J1=J1, J2_list=J2_list, reps=reps, beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method)

# ==== #

def run_and_plot_lattices_spin(lattices: List[Tuple[str, Dict[int, Tuple[float,float]], List[Tuple[int,int]]]],
                               *,
                               J1: float = 1.0,
                               J2_list: np.ndarray = None,
                               reps: int = 2,
                               beta: float = 30.0,
                               maxiter: int = 500,
                               n_restarts: int = 8,
                               method: str = "Nelder-Mead"):
    """
    Run spin-only scans for multiple lattices (e.g., L=1,2,4) efficiently.
    Reuses warm-starts per lattice (via continuation_scan_J2) and caches whole scans.
    Produces per-lattice (i) E vs J2 & S(q) plots and (ii) phase-indicator plots.
    Returns a dict: name -> {'scan': scan_dict, 'analysis': analysis_dict}.
    """
    if J2_list is None:
        J2_list = np.linspace(0.0, 0.6, 13)
    out = {}

    for (name, pos, edges) in lattices:
        # For heavier lattices, you may want to slightly relax optimizer load
        # (example heuristics: fewer restarts or iterations). Here we keep the
        # same knobs but you can override when calling this function.
        scan, analysis = spin_scan_continuation_cached(
            name, pos, edges,
            J1=J1, J2_list=J2_list, reps=reps,
            beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method
        )
        # Plots
        plot_spin_scan(scan)
        plot_phase_indicators(scan, analysis, title=f"{name} spin-only phase indicators")
        out[name] = {"scan": scan, "analysis": analysis}
    return out

# ==== #

#########################################
# Results saving utilities              #
#########################################

def load_results_from_pickle(filepath):
    """
    Load results from a pickle file.

    Parameters:
    -----------
    filepath : str
        Path to the pickle file

    Returns:
    --------
    dict : The saved data dictionary

    Example:
    --------
    # Load VQD results
    data = load_results_from_pickle("results/20250108_123456/L1_vqd_energies.pkl")
    energies = data["energies"]
    states = data["states"]
    params = data["params"]

    # Load scan results
    scan_data = load_results_from_pickle("results/20250108_123456/L1_J2_scan.pkl")
    scan = scan_data["scan"]
    analysis = scan_data["analysis"]
    """
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data

def setup_results_directory(base_dir="results"):
    """
    Create results directory with timestamp subdirectory.
    Returns the path to the results subdirectory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_path = os.path.join(base_dir, timestamp)
    os.makedirs(results_path, exist_ok=True)
    print(f"Results will be saved to: {results_path}")
    return results_path

def save_vqd_results_to_pickle(results, filename, results_dir, lattice_params=None):
    """
    Save VQD results to pickle file including all states (eigenvectors).

    Parameters:
    -----------
    results : dict
        VQD results dictionary containing 'energies', 'params', 'states', etc.
    filename : str
        Base filename (without extension)
    results_dir : str
        Directory to save results
    lattice_params : dict, optional
        Additional parameters like J1, J2, reps, etc.
    """
    filepath = os.path.join(results_dir, f"{filename}.pkl")

    # Create a complete results dictionary including eigenvectors
    save_data = {
        "energies": results["energies"],
        "params": results["params"],
        "states": results["states"],  # Statevectors (eigenvectors)
        "hist": results.get("hist", None),
        "lattice_params": lattice_params,
    }

    # Save as pickle
    with open(filepath, 'wb') as f:
        pickle.dump(save_data, f)

    print(f"Saved VQD results (including eigenvectors) to: {filepath}")

    return filepath


def save_scan_results_to_pickle(scan, analysis, filename, results_dir, lattice_name=None):
    """
    Save J2 scan results to pickle file.

    Parameters:
    -----------
    scan : dict
        Scan results with J2, E0, E1, E2, Sq data
    analysis : dict
        Analysis results with gap, DeltaS, etc.
    filename : str
        Base filename (without extension)
    results_dir : str
        Directory to save results
    lattice_name : str, optional
        Name of the lattice (L=1, L=2, L=4)
    """
    filepath = os.path.join(results_dir, f"{filename}.pkl")

    # Save complete data as pickle
    save_data = {
        "scan": scan,
        "analysis": analysis,
        "lattice_name": lattice_name,
    }

    with open(filepath, 'wb') as f:
        pickle.dump(save_data, f)

    print(f"Saved scan results to: {filepath}")

    return filepath

def save_spin_correlations_to_pickle(state, pos, edges, filename, results_dir, lattice_params=None):
    """
    Save spin correlation measurements to pickle file.

    Parameters:
    -----------
    state : Statevector
        Quantum state to measure
    pos : dict
        Site positions
    edges : list
        Edges defining NN pairs
    filename : str
        Base filename
    results_dir : str
        Directory to save results
    lattice_params : dict, optional
        Additional parameters like J1, J2, etc.
    """
    filepath = os.path.join(results_dir, f"{filename}.pkl")

    # Get NN and NNN pairs
    NN = sorted({_sort_edge(*e) for e in edges})
    NNN, _ = find_NNN_pairs(edges)

    # Measure correlations
    nn_corr = measure_SdotS_pairs(state, pos, NN)
    nnn_corr = measure_SdotS_pairs(state, pos, NNN)

    # Save as pickle
    save_data = {
        "nn_correlations": nn_corr,
        "nnn_correlations": nnn_corr,
        "lattice_params": lattice_params,
    }

    with open(filepath, 'wb') as f:
        pickle.dump(save_data, f)

    print(f"Saved spin correlations to: {filepath}")

    return filepath

###############################
# run and save demo           #
###############################

def run_and_save_demo_L1(J1=1.0, J2=0.3, reps=2, results_dir=None):
    """Run L=1 demo and save results to CSV"""
    if results_dir is None:
        results_dir = setup_results_directory()

    print("\n" + "="*60)
    print(f"Running L=1 demo with J1={J1}, J2={J2}, reps={reps}")
    print("="*60 + "\n")

    # Run VQD
    ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=J1, J2=J2, reps=reps)
    H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=J1, J2=J2)
    res = vqd_auto(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=10),
            dict(beta=30.0, maxiter=500, method="Nelder-Mead")
        )
    )

    # Save VQD energies and parameters
    lattice_params = {"lattice": "L=1", "J1": J1, "J2": J2, "reps": reps}
    save_vqd_results_to_pickle(res, "L1_vqd_energies", results_dir, lattice_params)

    # Save spin correlations
    gs = res["states"][0]
    save_spin_correlations_to_pickle(gs, pos1, E1, "L1_spin_correlations", results_dir, lattice_params)

    # Calculate and save structure factor
    Sq = spin_structure_factor(gs, pos1, qvec=(np.pi, np.pi))
    sq_filepath = os.path.join(results_dir, "L1_structure_factor.pkl")
    sq_data = {
        "structure_factor": Sq,
        "q_vector": (np.pi, np.pi),
        "lattice_params": lattice_params,
    }
    with open(sq_filepath, 'wb') as f:
        pickle.dump(sq_data, f)
    print(f"Saved structure factor to: {sq_filepath}")

    print("\n" + "="*60)
    print(f"L=1 results saved to: {results_dir}")
    print("="*60 + "\n")

    return res, results_dir

def run_and_save_demo_L2(J1=1.0, J2=0.3, reps=2, results_dir=None):
    """Run L=2 demo and save results to CSV"""
    if results_dir is None:
        results_dir = setup_results_directory()

    print("\n" + "="*60)
    print(f"Running L=2 demo with J1={J1}, J2={J2}, reps={reps}")
    print("="*60 + "\n")

    # Run VQD
    ans_spin = SpinJ1J2SymAnsatz(pos2, E2, J1=J1, J2=J2, reps=reps)
    H_spin, meta = build_J1J2_spin_pauli(pos2, E2, J1=J1, J2=J2)
    res = vqd_auto(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6),
            dict(beta=30.0, maxiter=400, method="Nelder-Mead")
        )
    )

    # Save results
    lattice_params = {"lattice": "L=2", "J1": J1, "J2": J2, "reps": reps}
    save_vqd_results_to_pickle(res, "L2_vqd_energies", results_dir, lattice_params)

    # Save spin correlations
    gs = res["states"][0]
    save_spin_correlations_to_pickle(gs, pos2, E2, "L2_spin_correlations", results_dir, lattice_params)

    # Calculate and save structure factor
    Sq = spin_structure_factor(gs, pos2, qvec=(np.pi, np.pi))
    sq_filepath = os.path.join(results_dir, "L2_structure_factor.pkl")
    sq_data = {
        "structure_factor": Sq,
        "q_vector": (np.pi, np.pi),
        "lattice_params": lattice_params,
    }
    with open(sq_filepath, 'wb') as f:
        pickle.dump(sq_data, f)
    print(f"Saved structure factor to: {sq_filepath}")

    print("\n" + "="*60)
    print(f"L=2 results saved to: {results_dir}")
    print("="*60 + "\n")

    return res, results_dir

def run_and_save_demo_L4(J1=1.0, J2=0.3, reps=2, results_dir=None):
    """Run L=4 demo and save results to CSV"""
    if results_dir is None:
        results_dir = setup_results_directory()

    print("\n" + "="*60)
    print(f"Running L=4 demo with J1={J1}, J2={J2}, reps={reps}")
    print("="*60 + "\n")

    # Run VQD
    ans_spin = SpinJ1J2SymAnsatz(pos4, E4, J1=J1, J2=J2, reps=reps)
    H_spin, meta = build_J1J2_spin_pauli(pos4, E4, J1=J1, J2=J2)
    res = vqd_auto(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=300, method="Nelder-Mead", n_restarts=4),
            dict(beta=30.0, maxiter=300, method="Nelder-Mead")
        )
    )

    # Save results
    lattice_params = {"lattice": "L=4", "J1": J1, "J2": J2, "reps": reps}
    save_vqd_results_to_pickle(res, "L4_vqd_energies", results_dir, lattice_params)

    # Save spin correlations
    gs = res["states"][0]
    save_spin_correlations_to_pickle(gs, pos4, E4, "L4_spin_correlations", results_dir, lattice_params)

    # Calculate and save structure factor
    Sq = spin_structure_factor(gs, pos4, qvec=(np.pi, np.pi))
    sq_filepath = os.path.join(results_dir, "L4_structure_factor.pkl")
    sq_data = {
        "structure_factor": Sq,
        "q_vector": (np.pi, np.pi),
        "lattice_params": lattice_params,
    }
    with open(sq_filepath, 'wb') as f:
        pickle.dump(sq_data, f)
    print(f"Saved structure factor to: {sq_filepath}")

    print("\n" + "="*60)
    print(f"L=4 results saved to: {results_dir}")
    print("="*60 + "\n")

    return res, results_dir

def run_and_save_J2_scan(lattice_name, J1=1.0, J2_list=None, reps=2,
                         beta=30.0, maxiter=500, n_restarts=8, results_dir=None):
    """
    Run J2 scan for a specific lattice and save results.

    Parameters:
    -----------
    lattice_name : str
        'L=1', 'L=2', or 'L=4'
    """
    if results_dir is None:
        results_dir = setup_results_directory()

    if J2_list is None:
        J2_list = np.linspace(0.0, 0.6, 13)

    print("\n" + "="*60)
    print(f"Running J2 scan for {lattice_name}")
    print(f"J2 range: {J2_list[0]:.3f} to {J2_list[-1]:.3f} ({len(J2_list)} points)")
    print("="*60 + "\n")

    # Select lattice
    if lattice_name == "L=1":
        pos, edges = pos1, E1
    elif lattice_name == "L=2":
        pos, edges = pos2, E2
    elif lattice_name == "L=4":
        pos, edges = pos4, E4
    else:
        raise ValueError(f"Unknown lattice: {lattice_name}")

    # Run scan
    scan, analysis = spin_scan_continuation_cached(
        lattice_name, pos, edges,
        J1=J1, J2_list=J2_list, reps=reps,
        beta=beta, maxiter=maxiter,
        n_restarts=n_restarts, method="Nelder-Mead"
    )

    # Save results
    filename = f"{lattice_name.replace('=', '')}_J2_scan"
    save_scan_results_to_pickle(scan, analysis, filename, results_dir, lattice_name)

    print("\n" + "="*60)
    print(f"{lattice_name} J2 scan results saved to: {results_dir}")
    print("="*60 + "\n")

    return scan, analysis, results_dir


###############################
# run and save demo - seokhun ansatz ver   #
###############################

def run_and_save_demo_L1_seokhun(J1=1.0, J2=0.3, reps=2, results_dir=None):
    """Run L=1 demo using build_ansatz and save results"""
    if results_dir is None:
        results_dir = setup_results_directory()

    print("\n" + "="*60)
    print(f"Running L=1 demo (seokhun ansatz) with J1={J1}, J2={J2}, reps={reps}")
    print("="*60 + "\n")

    # Get L=1 lattice
    pos, edges = pos1, E1
    nn_edges = edges
    nnn_edges, _ = find_NNN_pairs(edges)
    
    # Define mixer layers and pairs for L=1
    # mixer_layers = [[(0,1), (5,6)],
    #                 [(0,3), (2,4)],
    #                 [(1,2), (6,7)],
    #                 [(3,5), (4,7)]]
    mixer_layers = []
    pairs = [(0,1), (2,4), (3,5), (6,7)]
    
    # Build ansatz using build_ansatz function
    qc_ansatz = build_ansatz(
        p_layers=reps,
        n=len(pos),
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs
    )
    
    # Create wrapper class to match expected interface
    class AnsatzWrapper:
        def __init__(self, circuit, pos, edges):
            self.circuit = circuit
            self.pos = pos  # Add pos attribute
            self.edges = edges  # Add edges attribute
            self._num_parameters = len(circuit.parameters)
            
        def num_parameters(self):
            return self._num_parameters
            
        def build(self, thetas):
            return self.circuit.assign_parameters(thetas)
            
        @property
        def spin_only_flag(self):
            return True
            
        @property
        def fermion_only_flag(self):
            return False
    
    ans_spin = AnsatzWrapper(qc_ansatz, pos, edges)
    
    # Build Hamiltonian
    H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    
    # Run VQD
    res = vqd_auto(
        ans_spin, H_spin, k_levels=3,
        use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=1000, method="Nelder-Mead", n_restarts=2),
            dict(beta=30.0, maxiter=1000, method="Nelder-Mead")
        )
    )

    # Save results...
    lattice_params = {"lattice": "L=1", "J1": J1, "J2": J2, "reps": reps, "ansatz": "seokhun"}
    save_vqd_results_to_pickle(res, "L1_seokhun_vqd_energies", results_dir, lattice_params)

    gs = res["states"][0]
    save_spin_correlations_to_pickle(gs, pos, edges, "L1_seokhun_spin_correlations", results_dir, lattice_params)

    Sq = spin_structure_factor(gs, pos, qvec=(np.pi, np.pi))
    sq_filepath = os.path.join(results_dir, "L1_seokhun_structure_factor.pkl")
    sq_data = {
        "structure_factor": Sq,
        "q_vector": (np.pi, np.pi),
        "lattice_params": lattice_params,
    }
    with open(sq_filepath, 'wb') as f:
        pickle.dump(sq_data, f)
    print(f"Saved structure factor to: {sq_filepath}")

    print(f"L=1 seokhun results saved to: {results_dir}")
    return res, results_dir


def run_and_save_demo_L1_seokhun_SLSQP(J1=1.0, J2=0.3, reps=5, results_dir=None):
    """Run L=1 demo using build_ansatz and save results"""
    if results_dir is None:
        results_dir = setup_results_directory()

    print("\n" + "="*60)
    print(f"Running L=1 demo (seokhun ansatz) with J1={J1}, J2={J2}, reps={reps}")
    print("="*60 + "\n")

    # Get L=1 lattice
    pos, edges = pos1, E1
    nn_edges = edges
    nnn_edges, _ = find_NNN_pairs(edges)
    
    # Define mixer layers and pairs for L=1
    mixer_layers = [[(0,1), (5,6)],
                    [(0,3), (2,4)],
                    [(1,2), (6,7)],
                    [(3,5), (4,7)]]

    pairs = custom_vbs_pairing('L=1')  # L=1 singlet pairs
    H, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)

    # Build ansatz (parametric only) and initialization circuit
    ans_parametric, init_circuit = build_ansatz(
        p_layers=reps,
        n=len(pos),
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs,
        return_init=True  # Get both parametric and init circuits
    )

    # Combine init + parametric for VQD
    ans_full = init_circuit.compose(ans_parametric)

    # VQD 설정 및 실행
    estimator = StatevectorEstimator(seed=42)
    sampler = StatevectorSampler(seed=42)
    fidelity = ComputeUncompute(sampler)

    for r in range(3):
        opt = COBYLA(maxiter=1000)
        vqd = VQD(estimator, fidelity, ans_full, opt, k=3)
        res = vqd.compute_eigenvalues(operator=H)
        energy = res.eigenvalues
        print(f"Run {r+1}/3 - Energies: {energy}")

    ###############################
    # 저장
    ###############################

    lattice_params = {"lattice": "L=1", "J1": J1, "J2": J2, "reps": reps}
    save_vqd_results_to_pickle(res, "L1_vqd_energies", results_dir, lattice_params)

    # Save spin correlations
    gs = res["states"][0]
    save_spin_correlations_to_pickle(gs, pos1, E1, "L1_spin_correlations", results_dir, lattice_params)

    # Calculate and save structure factor
    Sq = spin_structure_factor(gs, pos1, qvec=(np.pi, np.pi))
    sq_filepath = os.path.join(results_dir, "L1_structure_factor.pkl")
    sq_data = {
        "structure_factor": Sq,
        "q_vector": (np.pi, np.pi),
        "lattice_params": lattice_params,
    }
    with open(sq_filepath, 'wb') as f:
        pickle.dump(sq_data, f)
    print(f"Saved structure factor to: {sq_filepath}")

    print("\n" + "="*60)
    print(f"L=1 results saved to: {results_dir}")
    print("="*60 + "\n")

    return res, results_dir


def run_and_save_demo_L2_seokhun_SLSQP(J1=1.0, J2=0.3, reps=5, results_dir=None):
    """Run L=2 demo using build_ansatz and save results"""
    if results_dir is None:
        results_dir = setup_results_directory()

    print("\n" + "="*60)
    print(f"Running L=2 demo (seokhun ansatz) with J1={J1}, J2={J2}, reps={reps}")
    print("="*60 + "\n")

    # Get L=2 lattice
    pos, edges = pos2, E2
    nn_edges = edges
    nnn_edges, _ = find_NNN_pairs(edges)
    
    # Define mixer layers and pairs for L=2
    mixer_layers = [[(0,1), (2,3), (4,7), (5,8), (9,10), (11,12)],
                    [(0,3), (1,4), (2,5), (6,9), (7,10), (8,11)],
                    [(3,6), (4,7), (5,8), (9,12)]] # 이거 수정해야할듯.

    pairs = custom_vbs_pairing('L=2')  # L=2 singlet pairs
    H, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)

    # Build ansatz (parametric only) and initialization circuit
    ans_parametric, init_circuit = build_ansatz(
        p_layers=reps,
        n=len(pos),
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs,
        return_init=True
    )

    # Combine init + parametric for VQE
    ans_full = init_circuit.compose(ans_parametric)

    # VQE 설정 및 실행
    estimator = StatevectorEstimator(seed=42)
    for r in range(3):
        opt = SLSQP(maxiter=5000)
        vqe = VQE(estimator, ans_full, opt)
        res = vqe.compute_minimum_eigenvalue(operator=H)
        energy = float(np.real(res.eigenvalue))
        print(f"Run {r+1}/3 - Energy: {energy}")

#########################################
# Main execution functions              #
#########################################

# Main execution block
if __name__ == "__main__":
    # Disable matplotlib display (for headless/tmux execution)
    plt.ioff()
    plt.switch_backend('Agg')

    # Setup results directory
    results_dir = setup_results_directory("results")

    print("\n" + "="*60)
    print("VQE J1-J2 Lieb Lattice Calculation")
    print("="*60 + "\n")

    # Example: Run L=1 demo
    # Uncomment to run:
    # res_L1, _ = run_and_save_demo_L1(J1=1.0, J2=0.3, reps=2, results_dir=results_dir)

    # Example: Run L=2 demo
    # Uncomment to run:
    # res_L2, _ = run_and_save_demo_L2(J1=1.0, J2=0.3, reps=2, results_dir=results_dir)

    # Example: Run L=4 demo
    # Uncomment to run:
    # res_L4, _ = run_and_save_demo_L4(J1=1.0, J2=0.3, reps=2, results_dir=results_dir)

    # Example: Run J2 scan for L=1
    # Uncomment to run:
    # scan_L1, analysis_L1, _ = run_and_save_J2_scan(
    #     "L=1", J1=1.0, J2_list=np.linspace(0.0, 0.6, 13),
    #     reps=2, beta=30.0, maxiter=500, n_restarts=8,
    #     results_dir=results_dir
    # )

    print("\n" + "="*60)
    print("To run calculations, uncomment the desired function calls")
    print("in the if __name__ == '__main__': block")
    print("="*60 + "\n")
