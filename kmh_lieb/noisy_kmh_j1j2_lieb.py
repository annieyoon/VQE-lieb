import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import List, Tuple, Dict, Optional
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp, Pauli
from itertools import combinations
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import EstimatorV2 as AerEstimator
from qiskit_aer.noise import NoiseModel, depolarizing_error

# === # 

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

# === # 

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

pos1, E1 = lieb_L1()
pos2, E2 = lieb_L2()
pos4, E4 = lieb_L4()


fig, axs = plt.subplots(1,3, figsize=(12,4))
plot_lieb(pos1, E1, ax=axs[0], title="L=1")
plot_lieb(pos2, E2, ax=axs[1], title="L=2")
plot_lieb(pos4, E4, ax=axs[2], title="L=4")
plt.tight_layout()
plt.show()

# === # 

# ========= Hamiltonian builders for Lieb clusters (KMH + optional J1-J2) =========
# Requires: the pos, edges from your lieb_L1/L2/L4 functions.
# JW ordering: mode index = 2*site + spin (spin=0:↑, 1:↓)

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
    G = build_adj(edges)
    NN = { _sort_edge(u,v) for u,v in edges }
    nnn_paths = {}
    for i in G:
        for k in G[i]:
            for j in G[k]:
                if j == i: 
                    continue
                ij = _sort_edge(i,j)
                if ij in NN:       # skip direct NN
                    continue
                if ij not in nnn_paths:
                    nnn_paths[ij] = set()
                nnn_paths[ij].add(k)
    NNN = sorted(nnn_paths.keys())
    return NNN, nnn_paths

def intrinsic_soc_nu(pos, i, j, commons):
    """
    Kane–Mele intrinsic SOC sign ν_{ij} from geometry:
    For each path i -> k -> j, take sign of z-component of (r_k - r_i) x (r_j - r_k),
    sum signs and take overall sign.
    Returns +1, -1 (0 -> treat as 0; usually won't happen on proper Lieb geometry).
    """
    def sgn(x):
        return 1 if x>0 else (-1 if x<0 else 0)
    total = 0
    xi, yi = pos[i]
    xj, yj = pos[j]
    for k in commons:
        xk, yk = pos[k]
        v1 = (xk - xi, yk - yi)
        v2 = (xj - xk, yj - yk)
        cz = v1[0]*v2[1] - v1[1]*v2[0]     # 2D cross-product z-component
        total += sgn(cz)
    return 1 if total>0 else (-1 if total<0 else 0)

# ---------- Pauli string utilities (Qiskit uses little-endian labels) ----------
def _label_nqubits(n): return ['I']*n
def _to_label(s): return ''.join(s)

def jw_mode(site, spin):      # spin: 0(up), 1(down)
    return 2*site + spin

def jw_parity_indices(p, q):
    """Z string on modes strictly between min(p,q) and max(p,q) in JW ordering."""
    a, b = (p,q) if p<q else (q,p)
    return list(range(a+1, b))

def add_term(terms, label, coeff):
    terms.append((label, complex(coeff)))

def jw_number_op(nq, p, coeff):
    # n_p = (I - Z_p)/2
    s = _label_nqubits(nq); s[nq-1-p] = 'Z'
    add_term(nq_terms:=[], _to_label(s), -coeff/2)   # - (coeff/2) Z
    # constant shift (+coeff/2) * I
    add_term(nq_terms, 'I'*nq, coeff/2)
    return nq_terms

def jw_density_density_same_site(nq, p_up, p_dn, U):
    # U * n_up n_dn = U/4 * (I - Z_up - Z_dn + Z_up Z_dn)
    terms=[]
    add_term(terms, 'I'*nq,  U/4)
    s = _label_nqubits(nq); s[nq-1-p_up]='Z'
    add_term(terms, _to_label(s), -U/4)
    s = _label_nqubits(nq); s[nq-1-p_dn]='Z'
    add_term(terms, _to_label(s), -U/4)
    s = _label_nqubits(nq); s[nq-1-p_up]='Z'; s[nq-1-p_dn]='Z'
    add_term(terms, _to_label(s),  U/4)
    return terms

def jw_hopping_real(nq, p, q, t):
    """
    Real symmetric hopping:  -t (c†_p c_q + c†_q c_p)
      ->  -t/2 * ( X_p Z...Z X_q + Y_p Z...Z Y_q )
    """
    zidx = jw_parity_indices(p,q)
    terms=[]
    s = _label_nqubits(nq)
    s[nq-1-p]='X'; s[nq-1-q]='X'
    for z in zidx: s[nq-1-z]='Z'
    add_term(terms, _to_label(s), -t/2)
    # YY
    s = _label_nqubits(nq)
    s[nq-1-p]='Y'; s[nq-1-q]='Y'
    for z in zidx: s[nq-1-z]='Z'
    add_term(terms, _to_label(s), -t/2)
    return terms

def jw_hopping_imag(nq, p, q, alpha):
    """
    Imaginary antisymmetric:  alpha * i (c†_p c_q - c†_q c_p)
      ->  alpha/2 * ( X_p Z...Z Y_q - Y_p Z...Z X_q )
    (alpha is real; overall operator is Hermitian)
    """
    zidx = jw_parity_indices(p,q)
    terms=[]
    # X_p ... Y_q
    s = _label_nqubits(nq)
    s[nq-1-p]='X'; s[nq-1-q]='Y'
    for z in zidx: s[nq-1-z]='Z'
    add_term(terms, _to_label(s),  alpha/2)
    # - Y_p ... X_q
    s = _label_nqubits(nq)
    s[nq-1-p]='Y'; s[nq-1-q]='X'
    for z in zidx: s[nq-1-z]='Z'
    add_term(terms, _to_label(s), -alpha/2)
    return terms

def _diag_only_pairs(pos: Dict[int, Tuple[float, float]], pairs: List[Tuple[int, int]]):
    """|dx|==|dy| 인 대각선 쌍만 남긴다 (dy!=0 조건으로 수평/수직 2-step 배제)."""
    out = []
    for (i, j) in pairs:
        (xi, yi), (xj, yj) = pos[i], pos[j]
        dx, dy = (xj - xi), (yj - yi)
        if abs(dx) == abs(dy) and dy != 0:
            out.append((i, j))
    return sorted({_sort_edge(a, b) for (a, b) in out})

# ---------- KMH (TB + SOC + Hubbard U) : to SparsePauliOp ----------
def build_KMH_pauli(pos, edges, t=1.0, tp=0.0, lambda_SO=0.0, U=0.0, *,
                    soc_diagonals_only: bool = False):
    """
    Returns SparsePauliOp for Kane–Mele–Hubbard on the given Lieb cluster.
    - spinful fermions: 2 qubits per site (↑,↓); JW ordering: p=2*i + s
    - TB: -t on NN; -t' on NNN
    - SOC (intrinsic): i λ_SO ν_{ij} s_z on NNN → spin-dependent imaginary hopping
    - Hubbard: U ∑_i n_{i↑} n_{i↓}
    """
    sites = sorted(pos.keys())
    n_sites = len(sites)
    n_qubits = 2*n_sites
    site_index = {i: idx for idx, i in enumerate(sites)}   # compact 0..N-1 if needed

    # Build NN/NNN and SOC ν_ij
    NN = sorted({_sort_edge(u,v) for u,v in edges})
    NNN, nnn_paths = find_NNN_pairs(edges)

    # --- 여기에서 SOC용 NNN을 선택적으로 대각선만 남김
    NNN_soc = _diag_only_pairs(pos, NNN) if soc_diagonals_only else NNN
    nu = {}
    for (i, j) in NNN_soc:
        nu[(i, j)] = intrinsic_soc_nu(pos, i, j, nnn_paths[(i, j)])

    pauli_terms = []

    # (1) NN hopping: -t ∑_{<i,j>,σ} (c^†_{iσ} c_{jσ} + h.c.)
    for (i,j) in NN:
        for s in (0,1):   # spin up/down
            p = jw_mode(site_index[i], s)
            q = jw_mode(site_index[j], s)
            pauli_terms += jw_hopping_real(n_qubits, p, q, t)

    # (2) NNN hopping (real): -t' ...  → tp는 전체 NNN을 쓸지, SOC와 동일하게 제한할지 선택 가능
    if abs(tp) > 0:
        for (i, j) in (NNN_soc if soc_diagonals_only else NNN):
            for s in (0, 1):
                p = jw_mode(site_index[i], s)
                q = jw_mode(site_index[j], s)
                pauli_terms += jw_hopping_real(n_qubits, p, q, tp)

    # (3) intrinsic SOC: i λ_SO ν_{ij} s_z on NNN → SOC는 NNN_soc만 사용
    if abs(lambda_SO) > 0:
        for (i, j) in NNN_soc:
            vij = nu.get((i, j), 0)
            if vij == 0:
                continue
            for s, sigma in ((0, +1), (1, -1)):
                p = jw_mode(site_index[i], s)
                q = jw_mode(site_index[j], s)
                alpha = lambda_SO * sigma * vij
                pauli_terms += jw_hopping_imag(n_qubits, p, q, alpha)

    # (4) Hubbard U: U ∑_i n_{i↑} n_{i↓}
    if abs(U) > 0:
        for i in sites:
            iu = jw_mode(site_index[i], 0)
            idn= jw_mode(site_index[i], 1)
            pauli_terms += jw_density_density_same_site(n_qubits, iu, idn, U)

    # Pack to SparsePauliOp
    H = SparsePauliOp.from_list(pauli_terms).simplify()
    return H, {"n_qubits": n_qubits, "site_index": site_index, "NN": NN,
               "NNN": NNN, "NNN_soc": NNN_soc, "nu": nu}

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

    # Use the orientation-aware split and keep only diagonal NNN for J2
    J1_h, J1_v, J2_dA, J2_dB = split_J_channels(pos, edges)
    J2_pairs = sorted(set(J2_dA) | set(J2_dB))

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
    for (a,b) in J2_pairs:
        for ax in 'XYZ':
            terms.append((twoq_axis_label(a,b,ax), J2/4))

    H = SparsePauliOp.from_list(terms).simplify()
    return H, {"n_qubits": n, "NN": NN, "NNN": J2_pairs}

# === # 

# ================== VQD Ansatz Builder: KMH + J1J2 hybrid (JW mapping) ==================
# Works with your lieb_L1/L2/L4 (pos, edges). No exotic imports used.

# ---------- (2) Grouped Pauli-term builders (split by physics group) ----------
def build_KMH_groups(pos, edges, t=1.0, tp=0.0, lambda_SO=0.0, U=0.0, *,
                     soc_diagonals_only: bool = False):
    """
    Return dict of groups -> list[(label, coeff)], plus meta:
      groups: 'TB_NN', 'TB_NNN', 'SOC', 'Hubbard'
    """
    sites = sorted(pos.keys())
    n_sites = len(sites)
    n_qubits = 2*n_sites
    site_idx = {i: idx for idx,i in enumerate(sites)}

    NN = sorted({_sort_edge(u,v) for u,v in edges})
    NNN, nnn_paths = find_NNN_pairs(edges)
    NNN_soc = _diag_only_pairs(pos, NNN) if soc_diagonals_only else NNN

    groups = {'TB_NN':[], 'TB_NNN':[], 'SOC':[], 'Hubbard':[]}

    # NN hopping
    if abs(t)>0:
        for (i,j) in NN:
            for s in (0,1):
                p = jw_mode(site_idx[i], s)
                q = jw_mode(site_idx[j], s)
                groups['TB_NN'] += jw_hopping_real(n_qubits, p, q, t)

    # NNN hopping
    if abs(tp) > 0:
        for (i, j) in (NNN_soc if soc_diagonals_only else NNN):
            for s in (0, 1):
                p = jw_mode(site_idx[i], s)
                q = jw_mode(site_idx[j], s)
                groups['TB_NNN'] += jw_hopping_real(n_qubits, p, q, tp)

    # intrinsic SOC
    if abs(lambda_SO)>0:
        for (i,j) in NNN_soc:
            vij = intrinsic_soc_nu(pos, i, j, nnn_paths[(i,j)])
            if vij == 0: 
                continue
            for s, sigma in ((0,+1),(1,-1)):
                p = jw_mode(site_idx[i], s)
                q = jw_mode(site_idx[j], s)
                alpha = lambda_SO * sigma * vij
                groups['SOC'] += jw_hopping_imag(n_qubits, p, q, alpha)

    # Hubbard
    if abs(U)>0:
        for i in sites:
            iu = jw_mode(site_idx[i], 0)
            idn= jw_mode(site_idx[i], 1)
            groups['Hubbard'] += jw_density_density_same_site(n_qubits, iu, idn, U)

    meta = {"n_qubits": n_qubits, "site_index": site_idx, "NN": NN,
            "NNN": NNN, "NNN_soc": NNN_soc}
    return groups, meta

def build_J1J2_groups(pos, edges, J1=0.0, J2=0.0):
    sites = sorted(pos.keys()); n = len(sites)
    site_idx = {i: idx for idx,i in enumerate(sites)}
    NN = sorted({_sort_edge(u,v) for u,v in edges})

    # ⬇️ 이 두 줄로 교체
    # NNN, _ = find_NNN_pairs(edges)
    J1_h, J1_v, J2_dA, J2_dB = split_J_channels(pos, edges)
    J2_pairs = sorted(set(J2_dA) | set(J2_dB))

    def twoq_axis(i_site, j_site, ax):
        s = ['I']*n
        a = site_idx[i_site]; b = site_idx[j_site]
        s[n-1-a]=ax; s[n-1-b]=ax
        return ''.join(s)

    groups={'J1':[], 'J2':[]}
    if abs(J1)>0:
        for (a,b) in NN:
            for ax in 'XYZ':
                groups['J1'].append((twoq_axis(a,b,ax), J1/4))
    if abs(J2)>0:
        for (a,b) in J2_pairs:  # ⬅️ 대각 NNN만
            for ax in 'XYZ':
                groups['J2'].append((twoq_axis(a,b,ax), J2/4))
    meta={"n_qubits": n, "site_index": site_idx, "NN": NN, "NNN": J2_pairs}
    return groups, meta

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

# ---------- (4) Hybrid Ansatz builder ----------
class HybridVQDAnsatz:
    """
    One round (layer order):
      [TB_NN(theta_t)] → [TB_NNN(theta_tp)] → [SOC(theta_so)] → [Hubbard(theta_u)]
      → [J1(theta_j1)] → [J2(theta_j2)]
    Repeated 'reps' times. Any group with empty term-list is skipped.
    Parameter vector order per round: [theta_t, theta_tp, theta_so, theta_u, theta_j1, theta_j2]
    Total params = reps * (#nonempty groups)
    """
    def __init__(self, pos, edges, 
                 t=1.0, tp=0.0, lambda_SO=0.0, U=0.0,
                 J1=0.0, J2=0.0,
                 reps=1,
                 fermion_only=False, spin_only=False):
        self.pos, self.edges = pos, edges
        self.reps = int(reps)

        # Build group term lists
        self.kmh_groups, self.kmh_meta = build_KMH_groups(pos, edges, t, tp, lambda_SO, U) if not spin_only else ({k:[] for k in ['TB_NN','TB_NNN','SOC','Hubbard']}, {"n_qubits":0})
        self.j_groups,   self.j_meta   = build_J1J2_groups(pos, edges, J1, J2) if not fermion_only else ({k:[] for k in ['J1','J2']}, {"n_qubits":0})

        # Decide total qubits (fermion part dominates if present)
        self.n_qubits = self.kmh_meta["n_qubits"] if self.kmh_meta["n_qubits"]>0 else self.j_meta["n_qubits"]
        if self.kmh_meta["n_qubits"]>0 and self.j_meta["n_qubits"]>0:
            # NOTE: 여기서는 "전자부와 스핀부를 하나의 힐베르트 공간"으로 직접 붙이지 않는다.
            # 실제 혼합 모델을 한 회로에서 구현하려면 동일 힐베르트 공간 설계가 필요.
            # 본 ansatz는 "VQD용 trial state"로서 KMH 또는 J1J2를 선택·혼합해 사용할 수 있게 해둔 것.
            pass

        # Determine active group order and per-round param order
        order = []
        for key in ['TB_NN','TB_NNN','SOC','Hubbard','J1','J2']:
            if (key in self.kmh_groups and len(self.kmh_groups[key])>0) or (key in self.j_groups and len(self.j_groups[key])>0):
                order.append(key)
        self.group_order = order
        self.params_per_round = len(order)

        # Flags for ansatz type (for seed logic)
        self.spin_only_flag = bool(spin_only and not fermion_only)
        self.fermion_only_flag = bool(fermion_only and not spin_only)


    def num_parameters(self):
        return self.reps * self.params_per_round

    def build(self, thetas):
        """
        Build ansatz circuit for a given numpy array 'thetas' of length num_parameters().
        """
        if len(thetas)!= self.num_parameters():
            raise ValueError(f"theta length {len(thetas)} != expected {self.num_parameters()}")
        qc = QuantumCircuit(self.n_qubits, name="HybridVQD")
        idx = 0
        for _ in range(self.reps):
            for key in self.group_order:
                theta = float(thetas[idx]); idx += 1
                if key in self.kmh_groups and len(self.kmh_groups[key])>0:
                    evolve_group_trotter(qc, self.kmh_groups[key], theta)
                elif key in self.j_groups and len(self.j_groups[key])>0:
                    evolve_group_trotter(qc, self.j_groups[key], theta)
        return qc
    
# === # 

def _extract_pub_value(pub) -> float:
    """
    EstimatorV2 PubResult에서 첫 observable 기대값을 안전하게 추출.
    다양한 Aer/Qiskit 버전의 컨테이너(DataBin 등)를 모두 포괄하도록 설계.
    """
    # 케이스 A: 예전/다른 구현에서 pub.values 존재
    if hasattr(pub, "values"):
        arr = getattr(pub, "values")
        return float(np.real(np.array(arr).ravel()[0]))

    # 케이스 B: 표준 v2 — pub.data 가 DataBin 같은 컨테이너
    d = getattr(pub, "data", None)
    if d is not None:
        # 1) 널리 쓰이는 후보 키들 우선 시도
        preferred = ("evs", "values", "expvals", "expectations", "expectation", "means", "mean")
        for key in preferred:
            if hasattr(d, key):
                arr = getattr(d, key)
                return float(np.real(np.array(arr).ravel()[0]))
        # 2) dict 스타일 지원 시
        try:
            keys = None
            if hasattr(d, "keys"):  # dict-like
                keys = list(d.keys())
            elif hasattr(d, "__iter__") and not isinstance(d, (str, bytes)):
                # 일부 DataBin은 iteration으로 키를 노출
                keys = list(d)
            if keys:
                for k in preferred + tuple(keys):
                    try:
                        if k in d:
                            arr = d[k]
                            return float(np.real(np.array(arr).ravel()[0]))
                    except Exception:
                        pass
        except Exception:
            pass
        # 3) 최후: public 속성 전수 스캔(휴리스틱)
        for name in dir(d):
            if name.startswith("_"):
                continue
            try:
                val = getattr(d, name)
                # 숫자형(스칼라/배열)만 후보로
                arr = np.array(val)
                if arr.size >= 1 and np.issubdtype(arr.dtype, np.number):
                    return float(np.real(arr.ravel()[0]))
            except Exception:
                continue

    raise AttributeError("Unsupported PubResult format: cannot find expectation value field.")

# === # 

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

# ========= Aer / Estimator path (shot-based, no Statevector) =========
# 노이즈 모델 정의
noise_model = NoiseModel()
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.001, 1),
                                        ['x','y','z','h','s','sdg','rx','ry','rz'])
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.01, 2),
                                        ['cx','cz','iswap','cp'])
noise_model.add_all_qubit_quantum_error(depolarizing_error(0.02, 3),
                                        ['cswap'])
# AerEstimator 생성
AER_ESTIMATOR = AerEstimator(
    options={
        "default_precision": 0.0,                 # 측정 샘플링 기반이면 0.0 유지
        "backend_options": {
            "noise_model": noise_model,
            "seed_simulator": 1234,
            "max_parallel_threads": 8,           # EC2 vCPU에 맞춰 조정
        },
        "run_options": {
            "shots": 8192                         # 기본 shots (run()에서 덮어쓸 수 있음)
        }
    }
)
# --- EstimatorV2용 기대값 계산 (Hamiltonian 에너지) ---
def expectation_estimator(circ: QuantumCircuit, H: SparsePauliOp, *,
                          estimator: AerEstimator = AER_ESTIMATOR,
                          shots: int = 8192) -> float:
    pubs = [(circ, [H], [])]
    job  = estimator.run(pubs)           # shots는 AER_ESTIMATOR 옵션에서 관리
    res  = job.result()                  # PrimitiveResult
    pub0 = res[0]                        # PubResult
    return _extract_pub_value(pub0)

# --- (이미 OK) ancilla Z 연산자: 수정 불필요 ---
def _pauli_Z_on_qubit(n_qubits: int, q: int) -> SparsePauliOp:
    s = ['I'] * n_qubits
    s[n_qubits - 1 - q] = 'Z'
    return SparsePauliOp.from_list([(''.join(s), 1.0)])


# --- EstimatorV2용 SWAP 테스트 (|<φ|ψ>|^2 = <Z_anc>) ---
def overlap2_swap_test_from_circuits(circ_psi: QuantumCircuit,
                                     circ_phi: QuantumCircuit,
                                     *,
                                     estimator: AerEstimator = AER_ESTIMATOR,
                                     shots: int = 4096) -> float:
    n = circ_psi.num_qubits
    if circ_phi.num_qubits != n:
        raise ValueError("SWAP test: circuit size mismatch")

    total = 1 + 2*n
    qc = QuantumCircuit(total, name="swap_test")
    qc.compose(circ_psi, qubits=list(range(1, 1+n)), inplace=True)
    qc.compose(circ_phi, qubits=list(range(1+n, 1+2*n)), inplace=True)
    qc.h(0)
    for i in range(n):
        qc.cswap(0, 1+i, 1+n+i)
    qc.h(0)

    Z_anc = _pauli_Z_on_qubit(total, 0)
    pubs  = [(qc, [Z_anc], [])]
    job   = estimator.run(pubs)
    res   = job.result()
    pub0  = res[0]
    val   = _extract_pub_value(pub0)     # ⟨Z_anc⟩ = |⟨φ|ψ⟩|^2
    return float(min(1.0, max(0.0, float(val))))

def overlap2_swap_test_from_params(ansatz,
                                   theta: np.ndarray,
                                   theta_ref: np.ndarray,
                                   *,
                                   estimator: AerEstimator = AER_ESTIMATOR,
                                   shots: int = 4096) -> float:
    circ_psi = circuit_from_ansatz(ansatz, theta)
    circ_phi = circuit_from_ansatz(ansatz, theta_ref)
    return overlap2_swap_test_from_circuits(
        circ_psi, circ_phi, estimator=estimator, shots=shots
    )

def fermion_half_filling_seed_circuit(pos, pattern='alt'):
    """
    JW ordering과 일관되게 half-filling(|N_sites electrons|) 제품상태를 만든다.
    pattern='alt': 사이트 인덱스 짝/홀에 따라 ↑/↓를 번갈아 채워 Sz≈0 유지.
    """
    sites = sorted(pos.keys())
    n_sites = len(sites)
    n_qubits = 2 * n_sites
    site_index = {i: idx for idx, i in enumerate(sites)}
    qc = QuantumCircuit(n_qubits, name="half_filling_seed")

    # JW 모드 인덱스: p = 2*site_idx + spin (spin=0: up, 1: down)
    for k, i in enumerate(sites):
        s = k % 2          # 0,1,0,1,... 로 번갈아 스핀 채움 → Sz ≈ 0
        p = 2*site_index[i] + s
        q = n_qubits - 1 - p   # little-endian 라벨 ↔ 큐빗 인덱스 변환
        qc.x(q)                # 해당 모드 점유(|1>)로 설정
    return qc

def circuit_from_ansatz(ansatz, thetas):
    """
    씨앗(시드) ∘ ansatz 회로만 생성(시뮬레이션 없음).
    지금까지 state_from_ansatz가 하던 논리를 그대로 쓰되 Statevector 안 씀.
    """
    qc_ans = ansatz.build(thetas)
    base = QuantumCircuit(qc_ans.num_qubits)

    # 스핀 전용 triad 시드
    if getattr(ansatz, 'spin_only_flag', False) and not getattr(ansatz, 'fermion_only_flag', False):
        seed = build_tri_seed_circuit_tbweighted(
            ansatz.pos, getattr(ansatz, 'edges', []),
            Delta=1.0, phi_total=np.pi/2, pick='ground',
            leftover_mode='Ry', eps=0.2, base='neel'
        )
        if seed.num_qubits != qc_ans.num_qubits:
            raise ValueError("Triad seed qubit mismatch")
        base = seed

    # 전자 전용 half-filling 시드
    elif getattr(ansatz, 'fermion_only_flag', False) and not getattr(ansatz, 'spin_only_flag', False):
        seed = fermion_half_filling_seed_circuit(ansatz.pos, pattern='alt')
        if seed.num_qubits != qc_ans.num_qubits:
            raise ValueError("Fermion seed qubit mismatch")
        base = seed

    return base.compose(qc_ans)

# ---- Build state from ansatz parameters ----
def state_from_ansatz(ansatz, thetas: np.ndarray) -> Statevector:
    circ = circuit_from_ansatz(ansatz, thetas)
    return Statevector.from_label('0'*circ.num_qubits).evolve(circ)

# ---- Overlap with previously found eigenstates (for VQD deflation) ----
def overlaps_squared(sv: Statevector, prev_states: List[Statevector]) -> List[float]:
    vals = []
    psi = sv.data
    for phi in prev_states:
        amp = np.vdot(phi.data, psi)   # <phi|psi>
        vals.append(float(np.abs(amp)**2))
    return vals

# ---- Spin-1/2 operators on 1 qubit/site (Heisenberg space) ----
# ---------- Triad-weighted initial seed (replaces previous seed logic) ----------
def triads_tilingA_centered(pos):
    """
    Return non-overlapping triads as (leg1, center, leg2) for L=1,2,4 layouts.
    Tiling A (no shared sites). Leftover sites are returned separately.
    """
    n = len(pos)
    if n == 8:     # L=1
        triads = [(1,0,3), (6,7,4)]   # centers: 0,7
    elif n == 13:  # L=2
        triads = [(1,0,5), (10,9,6), (3,4,7)]  # centers: 0,9,4
    elif n == 21:  # L=4
        triads = [(1,0,5), (3,4,7), (10,11,6), (17,16,13), (19,20,15)]
    else:
        raise ValueError("Unknown lattice size for tiling A (supported: L=1,2,4).")
    used = set(u for tri in triads for u in tri)
    leftovers = sorted(set(pos.keys()) - used)
    return triads, leftovers

def triad_tb_eigvec(Delta=1.0, pick='ground'):
    """
    Closed-form eigenvectors of 3×3 'TB-like' triad matrix:
       H = I + Delta * [[0,1,0],[1,0,1],[0,1,0]]  on (leg1, center, leg2).
    Returns (eigenvalue, normalized eigenvector).
    pick ∈ {'ground','mid','max'}.
    """
    vecs = np.array([
        [ 0.5,           1/np.sqrt(2),  0.5          ],  # leg1
        [-np.sqrt(2)/2,  0.0,           np.sqrt(2)/2 ],  # center
        [ 0.5,          -1/np.sqrt(2),  0.5          ],  # leg2
    ], dtype=float)
    evals = np.array([1 - np.sqrt(2)*Delta, 1.0, 1 + np.sqrt(2)*Delta], dtype=float)
    if pick in ('ground','min'):
        idx = 0
    elif pick in ('mid','middle'):
        idx = 1
    elif pick in ('max','top'):
        idx = 2
    else:
        raise ValueError("pick ∈ {'ground','mid','max'}")
    return evals[idx], vecs[:, idx]

def build_tri_seed_circuit_tbweighted(
        pos, edges, Delta=1.0, phi_total=np.pi/2, pick='ground',
        leftover_mode='AFM', eps=0.2, base='neel'):
    """
    Construct a spin-only seed circuit on 1 qubit/site using triad-weighted Heisenberg entanglers.
    For each triad (leg1,center,leg2), obtain eigenvector v=(w1,wc,w2), and split total angle:
        φ_ab = sgn(w1*wc) * phi_total * |w1*wc| / (|w1*wc|+|w2*wc|)
        φ_cb = sgn(w2*wc) * phi_total * |w2*wc| / (|w1*wc|+|w2*wc|)
    Apply U = exp[-i φ (XX+YY+ZZ)/4] on (leg1,center) and (leg2,center).
    leftovers: 'AFM' (do nothing beyond Néel) or 'Ry' (small Ry on leftovers).
    """
    triads, leftovers = triads_tilingA_centered(pos)
    n_sites = len(pos)
    qc = QuantumCircuit(n_sites, name="tri_seed_tbweighted")

    # prepare S^z sector
    if base == 'neel':
        for q in sorted(pos.keys())[::2]:
            qc.x(q)
    elif base == 'none':
        pass
    else:
        raise ValueError("base must be 'neel' or 'none'")

    # local eigenvector weights → pair angles
    _, v = triad_tb_eigvec(Delta=Delta, pick=pick)
    w1, wc, w2 = [float(x) for x in v]
    s1 = np.sign(w1*wc); s2 = np.sign(w2*wc)
    denom = abs(w1*wc) + abs(w2*wc)
    a1 = 0.0 if denom==0 else s1 * phi_total * (abs(w1*wc)/denom)
    a2 = 0.0 if denom==0 else s2 * phi_total * (abs(w2*wc)/denom)

    # helper to apply Heisenberg pair on sites (i,j)
    sites_sorted = sorted(pos.keys())
    site_index = {s: k for k, s in enumerate(sites_sorted)}
    def apply_pair(i_site_id, j_site_id, phi):
        a = site_index[i_site_id]; b = site_index[j_site_id]
        for ax in 'XYZ':
            lbl = _pauli_label_twoq(n_sites, a, b, ax)
            evolve_pauli_string(qc, lbl, phi/4.0)

    for (leg1, center, leg2) in triads:
        apply_pair(leg1, center, a1)
        apply_pair(leg2, center, a2)

    if leftover_mode.upper() == 'AFM':
        pass
    elif leftover_mode.upper() == 'RY':
        for j in leftovers:
            qc.ry(float(eps), j)
    else:
        raise ValueError("leftover_mode must be 'AFM' or 'Ry'")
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

def SdotS_operator(pos: Dict[int, Tuple[float,float]], i: int, j: int, coeff: float = 1.0) -> SparsePauliOp:
    """
    Heisenberg S_i·S_j on spin-1/2 qubits (1 qubit per site), with prefactor 'coeff'.
    S·S = 1/4 (XX + YY + ZZ) for i != j,
    and S_i·S_i = 3/4 * I for i == j.
    """
    sites = sorted(pos.keys())
    n = len(sites)
    site_index = {s: k for k, s in enumerate(sites)}

    if i == j:
        return SparsePauliOp.from_list([('I'*n, 0.75 * coeff)])

    a = site_index[i]; b = site_index[j]
    terms = []
    for ax in 'XYZ':
        lbl = _pauli_label_twoq(n_sites=n, i_site=a, j_site=b, axis=ax)
        terms.append((lbl, 0.25 * coeff))
    return SparsePauliOp.from_list(terms)

# === #

# 디버그: 반환 구조 확인
pubs = [(QuantumCircuit(1), [SparsePauliOp.from_list([("Z", 1.0)])], [])]
dbg_job = AER_ESTIMATOR.run(pubs)
dbg_res = dbg_job.result()
dbg_pub = dbg_res[0]
print("type(pub)=", type(dbg_pub))
print("dir(pub) has values?", hasattr(dbg_pub, "values"))
print("dir(pub) has data?", hasattr(dbg_pub, "data"))
if hasattr(dbg_pub, "data"):
    print("data type:", type(dbg_pub.data))
    if isinstance(dbg_pub.data, dict):
        print("data keys:", list(dbg_pub.data.keys()))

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
            theta = np.asarray(theta, dtype=float)
            sv = state_from_ansatz(ansatz, theta)
            E = expectation_sparse(sv, H)
            ovs = overlaps_squared(sv, prev_states)
            penalty = beta * sum(ovs)
            val = E + penalty

            # record
            hist["cost"].append(val)
            hist["E"].append(E)
            hist["overlaps"].append(ovs)
            return val

        x0 = init_theta.copy()
        opt = minimize(cost_fn, x0, method=method,
                       options={"maxiter": maxiter, "disp": False})

        theta_opt = np.asarray(opt.x, dtype=float)
        sv_opt = state_from_ansatz(ansatz, theta_opt)
        E_opt  = expectation_sparse(sv_opt, H)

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
                       verbose: bool = True):
    """
    VQD with multi-start per level + monotonicity enforcement.

    Changes vs previous version:
      - Use a local penalty beta_current (start at beta and escalate on demand)
      - Enforce non-decreasing energy levels by increasing beta when E_m < E_{m-1}
      - Final post-sort of (energies, states, params, hist) to guarantee E0 ≤ E1 ≤ E2

    Note: This keeps deflation anchors (prev_states) per iteration; post-sort only
    reorders the returned arrays for convenience of downstream use.
    """
    params_per = ansatz.num_parameters()
    prev_states = []
    results = {"energies": [], "states": [], "params": [], "hist": []}

    def one_opt(x0, beta_current):
        hist = {"cost": [], "E": [], "overlaps": []}

        def cost_fn(theta):
            sv = state_from_ansatz(ansatz, theta)
            E = expectation_sparse(sv, H)
            ovs = overlaps_squared(sv, prev_states)
            val = E + beta_current * sum(ovs)
            hist["cost"].append(val); hist["E"].append(E); hist["overlaps"].append(ovs)
            return val

        opt = minimize(cost_fn, x0, method=method, options={"maxiter": maxiter, "disp": False})
        theta_opt = np.asarray(opt.x, float)
        sv_opt = state_from_ansatz(ansatz, theta_opt)
        E_opt  = expectation_sparse(sv_opt, H)
        return E_opt, sv_opt, theta_opt, hist

    for m in range(k_levels):
        # initial trials with base beta
        beta_current = float(beta)
        trials = []
        for _ in range(n_restarts):
            x0 = np.random.uniform(-0.25, 0.25, size=params_per)
            trials.append(one_opt(x0, beta_current))
        trials.sort(key=lambda t: t[0])
        E_opt, sv_opt, theta_opt, hist = trials[0]

        # If this level's energy is below the previous, escalate penalty and retry a few times
        attempts = 0
        tol = 1e-8
        while m > 0 and E_opt < results["energies"][-1] - tol and attempts < 3:
            beta_current *= 2.0
            trials = []
            for _ in range(n_restarts):
                x0 = np.random.uniform(-0.25, 0.25, size=params_per)
                trials.append(one_opt(x0, beta_current))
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

def vqd_solve_restarts_estimator(ansatz,
                                 H: SparsePauliOp,
                                 k_levels: int = 3,
                                 *,
                                 estimator: AerEstimator = AER_ESTIMATOR,
                                 shots_energy: int = 8192,
                                 shots_overlap: int = 4096,
                                 beta: float = 20.0,
                                 maxiter: int = 400,
                                 method: str = "Nelder-Mead",
                                 n_restarts: int = 8,
                                 verbose: bool = True,
                                 init_theta: Optional[np.ndarray] = None):
    """
    Aer Estimator로 에너지, SWAP 테스트로 중첩을 쓰는 VQD.
    Supports warm-start via `init_theta` for level-0 (e.g., continuation over J2).
    반환: {'energies': [...], 'params': [...], 'hist': [...]}  (Statevector 없음)
    """
    params_per = ansatz.num_parameters()
    prev_params = []
    results = {"energies": [], "params": [], "hist": []}

    def one_opt(x0, beta_current):
        hist = {"cost": [], "E": [], "overlaps": []}
        def cost_fn(theta):
            theta = np.asarray(theta, float)
            circ = circuit_from_ansatz(ansatz, theta)
            E = expectation_estimator(circ, H, estimator=estimator, shots=shots_energy)
            ovs = [overlap2_swap_test_from_params(ansatz, theta, th_ref,
                                                  estimator=estimator, shots=shots_overlap)
                   for th_ref in prev_params]
            val = E + beta_current * sum(ovs)
            hist["cost"].append(val); hist["E"].append(E); hist["overlaps"].append(ovs)
            return val
        opt = minimize(cost_fn, x0, method=method, options={"maxiter": maxiter, "disp": False})
        theta_opt = np.asarray(opt.x, float)
        circ_opt = circuit_from_ansatz(ansatz, theta_opt)
        E_opt = expectation_estimator(circ_opt, H, estimator=estimator, shots=shots_energy)
        return E_opt, theta_opt, hist

    for m in range(k_levels):
        beta_current = float(beta)
        trials = []
        # Warm-start: include user-provided init_theta for level-0 as one trial
        if m == 0 and init_theta is not None:
            x0_ws = np.asarray(init_theta, dtype=float)
            if x0_ws.shape == (params_per,):
                trials.append(one_opt(x0_ws, beta_current))
        for _ in range(n_restarts):
            x0 = np.random.uniform(-0.25, 0.25, size=params_per)
            trials.append(one_opt(x0, beta_current))
        trials.sort(key=lambda t: t[0])
        E_opt, theta_opt, hist = trials[0]

        attempts = 0; tol = 1e-8
        while m>0 and E_opt < results["energies"][-1] - tol and attempts < 3:
            beta_current *= 2.0
            trials = []
            if m == 0 and init_theta is not None:
                x0_ws = np.asarray(init_theta, dtype=float)
                if x0_ws.shape == (params_per,):
                    trials.append(one_opt(x0_ws, beta_current))
            for _ in range(n_restarts):
                x0 = np.random.uniform(-0.25, 0.25, size=params_per)
                trials.append(one_opt(x0, beta_current))
            trials.sort(key=lambda t: t[0])
            E_opt, theta_opt, hist = trials[0]
            attempts += 1

        results["energies"].append(E_opt)
        results["params"].append(theta_opt)
        results["hist"].append(hist)
        prev_params.append(theta_opt)

        if verbose:
            if m>0 and E_opt < results["energies"][-2] - tol:
                print(f"[VQD*] level {m}: E = {E_opt:.8f} (best of {n_restarts} starts)  [warn: still &lt; level {m-1}]")
            else:
                print(f"[VQD*] level {m}: E = {E_opt:.8f} (best of {n_restarts} starts)")

    order = np.argsort(results["energies"])
    results["energies"] = [results["energies"][i] for i in order]
    results["params"]   = [results["params"][i]   for i in order]
    results["hist"]     = [results["hist"][i]     for i in order]
    return results

def vqd_auto_estimator(ansatz, H, k_levels=3, *,
                       spin_defaults=(dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=10,
                                           shots_energy=8192, shots_overlap=4096),
                                      dict(beta=30.0, maxiter=500, method="Nelder-Mead",
                                           shots_energy=8192, shots_overlap=4096)),
                       fermion_defaults=(dict(beta=8.0,  maxiter=250, method="Nelder-Mead", n_restarts=6,
                                              shots_energy=8192, shots_overlap=4096),
                                         dict(beta=8.0,  maxiter=250, method="Nelder-Mead",
                                              shots_energy=8192, shots_overlap=4096)),
                       use_restarts=True, verbose=True):
    is_spin = getattr(ansatz, 'spin_only_flag', False) and not getattr(ansatz, 'fermion_only_flag', False)
    if use_restarts:
        kwargs = (spin_defaults[0] if is_spin else fermion_defaults[0])
        return vqd_solve_restarts_estimator(ansatz, H, k_levels=k_levels, verbose=verbose, **kwargs)
    else:
        kwargs = (spin_defaults[1] if is_spin else fermion_defaults[1])
        return vqd_solve_restarts_estimator(ansatz, H, k_levels=k_levels, verbose=verbose, **kwargs)

def vqd_auto(ansatz, H, k_levels=3, *,
             spin_defaults=(dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=6),
                            dict(beta=30.0, maxiter=500, method="Nelder-Mead")),
             fermion_defaults=(dict(beta=8.0,  maxiter=300, method="Nelder-Mead", n_restarts=8),
                               dict(beta=8.0,  maxiter=300, method="Nelder-Mead")),
             use_restarts=True, verbose=True):
    """
    편의 래퍼:
      - spin-only ansatz  → spin_defaults (restarts / single-start 설정)
      - fermion-only ansatz → fermion_defaults
    use_restarts=False 로 두면 단일 시작 VQD(vqd_solve)로 동작.
    """
    is_spin    = getattr(ansatz, 'spin_only_flag', False) and not getattr(ansatz, 'fermion_only_flag', False)
    is_fermion = getattr(ansatz, 'fermion_only_flag', False) and not getattr(ansatz, 'spin_only_flag', False)
    if use_restarts:
        kwargs = (spin_defaults[0] if is_spin else fermion_defaults[0])
        return vqd_solve_restarts(ansatz, H, k_levels=k_levels, verbose=verbose, **kwargs)
    else:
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
            res = vqd_solve_restarts_estimator(ans, Hs, k_levels=k_levels, beta=beta, maxiter=maxiter,
                                            method=method, n_restarts=n_restarts, verbose=verbose)
        else:
            # 빠른 예열(옵션) — 짧게 1회 시작
            _ = vqd_solve_restarts_estimator(ans, Hs, k_levels=k_levels, beta=beta,
                                            maxiter=maxiter//2, method=method,
                                            n_restarts=1, verbose=False, init_theta=prev_theta)
            res = vqd_solve_restarts_estimator(ans, Hs, k_levels=k_levels, beta=beta, maxiter=maxiter,
                                            method=method, n_restarts=n_restarts, verbose=verbose, init_theta=prev_theta)

        prev_theta = res["params"][0].copy()
        results.append((j2, res))
    return results

# === # 

# --- Convergence plotting helpers (iteration-wise energy/cost and depth sweep) ---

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
                       n_restarts=8, title=None, reuse: Dict[int, Dict]=None,
                       solve_fn=vqd_solve_restarts):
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
            res = solve_fn(ans, H, k_levels=k_levels, beta=beta,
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

# === #

def measure_SdotS_pairs(state: Statevector,
                        pos: Dict[int, Tuple[float,float]],
                        pairs: List[Tuple[int,int]]):
    """
    Return dict {(i,j): <S_i · S_j>} using spin-1/2 1-qubit/site mapping.
    """
    out = {}
    for (i,j) in pairs:
        op = SdotS_operator(pos, i, j, coeff=1.0)  # 1 * S·S
        val = expectation_sparse(state, op)
        out[(i,j)] = val
    return out

# === #

def measure_SdotS_pairs_estimator(circ: QuantumCircuit,
                                  pos: Dict[int, Tuple[float,float]],
                                  pairs: List[Tuple[int,int]],
                                  *,
                                  estimator: AerEstimator = AER_ESTIMATOR,
                                  shots: int = 8192):
    out = {}
    for (i,j) in pairs:
        op = SdotS_operator(pos, i, j, coeff=1.0)
        out[(i,j)] = expectation_estimator(circ, op, estimator=estimator, shots=shots)
    return out

def spin_structure_factor_estimator(circ: QuantumCircuit,
                                    pos: Dict[int, Tuple[float,float]],
                                    qvec: Tuple[float,float],
                                    *,
                                    estimator: AerEstimator = AER_ESTIMATOR,
                                    shots: int = 8192):
    sites = sorted(pos.keys())
    N = len(sites)
    cache = {}
    val = 0.0
    for a in sites:
        for b in sites:
            key = (a,b) if a<=b else (b,a)
            if key not in cache:
                op = SdotS_operator(pos, key[0], key[1], coeff=1.0)
                cache[key] = expectation_estimator(circ, op, estimator=estimator, shots=shots)
            ev = cache[key]
            ra = np.array(pos[a]); rb = np.array(pos[b])
            phase = np.exp(1j * np.dot(qvec, (ra - rb)))
            val += phase * ev
    return float(np.real(val)/N)

# === # 

def spin_structure_factor(state: Statevector,
                          pos: Dict[int, Tuple[float,float]],
                          qvec: Tuple[float,float]):
    """
    Compute static spin structure factor S(q) on spin-1/2 (1 qubit/site) Hilbert space.
    """
    sites = sorted(pos.keys())
    N = len(sites)
    # precompute all S·S expectations
    cache = {}
    val = 0.0
    for a in sites:
        for b in sites:
            key = (a,b) if a<=b else (b,a)
            if key not in cache:
                op = SdotS_operator(pos, key[0], key[1], coeff=1.0)
                ev = expectation_sparse(state, op)
                cache[key] = ev
            ev = cache[key]
            ra = np.array(pos[a]); rb = np.array(pos[b])
            phase = np.exp(1j * np.dot(qvec, (ra - rb)))
            val += phase * ev
    return float(np.real(val)/N)

# === #

# ===== Demo wrapper (no auto-exec): L=1 spin J1–J2 energies + convergence =====
def demo_spin_L1(J1=1.0, J2=0.3, reps=2):
    ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=J1, J2=J2, reps=reps)
    H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=J1, J2=J2)
    res  = vqd_auto_estimator(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=10),
            dict(beta=30.0, maxiter=500, method="Nelder-Mead")
        )
    )
    print("Energies:", res["energies"])
    theta_gs = res["params"][0]
    circ_gs  = circuit_from_ansatz(ans_spin, theta_gs)
    Sq = spin_structure_factor_estimator(circ_gs, pos1, qvec=(np.pi, np.pi))
    print("S(q=pi,pi) =", Sq)
    pairs = [(0,1), (2,4), (3,5), (6,7), (1,3), (4,6)]
    sdots = measure_SdotS_pairs_estimator(circ_gs, pos1, pairs)
    print(sdots)
    current_reps_spin = ans_spin.reps
    report_convergence_and_depth(
        name="J1–J2 (L=1)",
        res_at_reps=res,
        build_ansatz_fn=lambda p: SpinJ1J2SymAnsatz(pos1, E1, J1=J1, J2=J2, reps=p),
        build_H_fn=lambda: H_spin,
        reps_list=[1,2,3,4],
        k_levels=3,
        sweep_kwargs=dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6,
                        reuse={current_reps_spin: res},
                        solve_fn=vqd_solve_restarts_estimator)
    )
    return res

# ===== Demo wrapper (no auto-exec): L=1 KMH (fermion-only) energies + convergence =====
def demo_kmh_L1(t=1.0, tp=0.2, lambda_SO=0.1, U=2.0, reps=2):
    ans_kmh = HybridVQDAnsatz(
        pos1, E1,
        t=t, tp=tp, lambda_SO=lambda_SO, U=U,
        J1=0.0, J2=0.0,
        reps=reps,
        fermion_only=True
    )
    H_kmh, _ = build_KMH_pauli(pos1, E1, t=t, tp=tp, lambda_SO=lambda_SO, U=U)
    res_kmh  = vqd_auto_estimator(
        ans_kmh, H_kmh, k_levels=3, use_restarts=True, verbose=True,
        fermion_defaults=(
            dict(beta=8.0, maxiter=250, method="Nelder-Mead", n_restarts=6),
            dict(beta=8.0, maxiter=250, method="Nelder-Mead")
        )
    )
    print("KMH energies:", res_kmh["energies"])
    current_reps_e = ans_kmh.reps
    report_convergence_and_depth(
        name="KMH (L=1)",
        res_at_reps=res_kmh,
        build_ansatz_fn=lambda p: HybridVQDAnsatz(pos1, E1, t=t, tp=tp, lambda_SO=lambda_SO, U=U, reps=p, fermion_only=True),
        build_H_fn=lambda: H_kmh,
        reps_list=[1,2,3],
        k_levels=3,
        sweep_kwargs=dict(beta=8.0, maxiter=200, method="Nelder-Mead", n_restarts=4, reuse={current_reps_e: res_kmh}, solve_fn=vqd_solve_restarts_estimator)
    )
    return res_kmh

# ===== Demo wrappers: L=2/L=4 spin (J1–J2) and KMH (fermion-only) =====
def demo_spin_L2(J1=1.0, J2=0.30, reps=2):
    ans_spin = SpinJ1J2SymAnsatz(pos2, E2, J1=J1, J2=J2, reps=reps)
    H_spin, _ = build_J1J2_spin_pauli(pos2, E2, J1=J1, J2=J2)
    res  = vqd_auto_estimator(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=10),
            dict(beta=30.0, maxiter=500, method="Nelder-Mead")
        )
    )
    print("Energies:", res["energies"])
    theta_gs = res["params"][0]
    circ_gs  = circuit_from_ansatz(ans_spin, theta_gs)
    Sq = spin_structure_factor_estimator(circ_gs, pos2, qvec=(np.pi, np.pi))
    print("S(q=pi,pi) =", Sq)
    pairs = [(0,1), (1,2), (8,9), (9,10), (0,5), (2,6)]
    sdots = measure_SdotS_pairs_estimator(circ_gs, pos2, pairs)
    print(sdots)
    current_reps_spin = ans_spin.reps
    report_convergence_and_depth(
        name="J1–J2 (L=2)",
        res_at_reps=res,
        build_ansatz_fn=lambda p: SpinJ1J2SymAnsatz(pos2, E2, J1=J1, J2=J2, reps=p),
        build_H_fn=lambda: H_spin,
        reps_list=[1,2,3,4],
        k_levels=3,
        sweep_kwargs=dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6,
                        reuse={current_reps_spin: res},
                        solve_fn=vqd_solve_restarts_estimator)
    )
    return res

def demo_kmh_L2(t=1.0, tp=0.2, lambda_SO=0.1, U=2.0, reps=2):
    ans_kmh = HybridVQDAnsatz(
        pos2, E2,
        t=t, tp=tp, lambda_SO=lambda_SO, U=U,
        J1=0.0, J2=0.0,
        reps=reps,
        fermion_only=True
    )
    H_kmh, _ = build_KMH_pauli(pos2, E2, t=t, tp=tp, lambda_SO=lambda_SO, U=U)
    res_kmh  = vqd_auto_estimator(
        ans_kmh, H_kmh, k_levels=3, use_restarts=True, verbose=True,
        fermion_defaults=(
            dict(beta=8.0, maxiter=250, method="Nelder-Mead", n_restarts=6),
            dict(beta=8.0, maxiter=250, method="Nelder-Mead")
        )
    )
    print("KMH energies (L=2):", res_kmh["energies"])
    current_reps_e = ans_kmh.reps
    report_convergence_and_depth(
        name="KMH (L=2)",
        res_at_reps=res_kmh,
        build_ansatz_fn=lambda p: HybridVQDAnsatz(pos2, E2, t=t, tp=tp, lambda_SO=lambda_SO, U=U, reps=p, fermion_only=True),
        build_H_fn=lambda: H_kmh,
        reps_list=[1,2,3],
        k_levels=3,
        sweep_kwargs=dict(beta=8.0, maxiter=200, method="Nelder-Mead", n_restarts=4, reuse={current_reps_e: res_kmh}, solve_fn=vqd_solve_restarts_estimator)
    )
    return res_kmh

def demo_spin_L4(J1=1.0, J2=0.30, reps=2):
    ans_spin = SpinJ1J2SymAnsatz(pos4, E4, J1=J1, J2=J2, reps=reps)
    H_spin, _ = build_J1J2_spin_pauli(pos4, E4, J1=J1, J2=J2)
    res  = vqd_auto_estimator(
        ans_spin, H_spin, k_levels=3, use_restarts=True, verbose=True,
        spin_defaults=(
            dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=10),
            dict(beta=30.0, maxiter=500, method="Nelder-Mead")
        )
    )
    print("Energies:", res["energies"])
    theta_gs = res["params"][0]
    circ_gs  = circuit_from_ansatz(ans_spin, theta_gs)
    Sq = spin_structure_factor_estimator(circ_gs, pos4, qvec=(np.pi, np.pi))
    print("S(q=pi,pi) =", Sq)
    pairs = [(0,1), (2,3), (8,9), (10,11), (16,17), (18,19)]
    sdots = measure_SdotS_pairs_estimator(circ_gs, pos4, pairs)
    print(sdots)
    current_reps_spin = ans_spin.reps
    report_convergence_and_depth(
        name="J1–J2 (L=4)",
        res_at_reps=res,
        build_ansatz_fn=lambda p: SpinJ1J2SymAnsatz(pos4, E4, J1=J1, J2=J2, reps=p),
        build_H_fn=lambda: H_spin,
        reps_list=[1,2,3,4],
        k_levels=3,
        sweep_kwargs=dict(beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6,
                        reuse={current_reps_spin: res},
                        solve_fn=vqd_solve_restarts_estimator)
    )
    return res

def demo_kmh_L4(t=1.0, tp=0.2, lambda_SO=0.1, U=2.0, reps=2):
    ans_kmh = HybridVQDAnsatz(
        pos4, E4,
        t=t, tp=tp, lambda_SO=lambda_SO, U=U,
        J1=0.0, J2=0.0,
        reps=reps,
        fermion_only=True
    )
    H_kmh, _ = build_KMH_pauli(pos4, E4, t=t, tp=tp, lambda_SO=lambda_SO, U=U)
    res_kmh  = vqd_auto_estimator(
        ans_kmh, H_kmh, k_levels=3, use_restarts=True, verbose=True,
        fermion_defaults=(
            dict(beta=8.0, maxiter=250, method="Nelder-Mead", n_restarts=6),
            dict(beta=8.0, maxiter=250, method="Nelder-Mead")
        )
    )
    print("KMH energies (L=4):", res_kmh["energies"])
    current_reps_e = ans_kmh.reps
    report_convergence_and_depth(
        name="KMH (L=4)",
        res_at_reps=res_kmh,
        build_ansatz_fn=lambda p: HybridVQDAnsatz(pos4, E4, t=t, tp=tp, lambda_SO=lambda_SO, U=U, reps=p, fermion_only=True),
        build_H_fn=lambda: H_kmh,
        reps_list=[1,2,3],
        k_levels=3,
        sweep_kwargs=dict(beta=8.0, maxiter=200, method="Nelder-Mead", n_restarts=4, reuse={current_reps_e: res_kmh}, solve_fn=vqd_solve_restarts_estimator)
    )
    return res_kmh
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
                  q_points=((np.pi,np.pi),(np.pi,0.0),(0.0,np.pi)),
                  shots_energy=8192, shots_overlap=4096):
    """
    Estimator(Aer) 버전: 모든 기대값/중첩을 shot-based로 계산.
    """
    if J2_list is None:
        J2_list = np.linspace(0.0, 0.6, 13)  # 0..0.6, 13 points
    out = {
        "J2": [], "E0": [], "E1": [], "E2": [],
        "Sq": {q: [] for q in q_points}
    }
    prev_theta = None  # 연속 스윕 웜스타트

    for J2 in J2_list:
        ans = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=reps)
        Hs, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)

        # level-0 시작점: 이전 지점 최적해를 warm-start로 사용
        res = vqd_solve_restarts_estimator(
            ans, Hs, k_levels=3,
            estimator=AER_ESTIMATOR,
            shots_energy=shots_energy, shots_overlap=shots_overlap,
            beta=beta, maxiter=maxiter, method=method, n_restarts=n_restarts,
            verbose=False,
            init_theta=prev_theta
        )
        # VQD 반환은 에너지 오름차순 정렬(E0≤E1≤E2) 보장
        E0,E1,E2 = res["energies"][:3]
        out["J2"].append(float(J2))
        out["E0"].append(float(E0)); out["E1"].append(float(E1)); out["E2"].append(float(E2))

        # GS 회로로 S(q) 측정(재계산 없음)
        theta_gs = res["params"][0]
        circ_gs  = circuit_from_ansatz(ans, theta_gs)
        for q in q_points:
            out["Sq"][q].append(
                float(spin_structure_factor_estimator(
                    circ_gs, pos, q, estimator=AER_ESTIMATOR, shots=shots_energy
                ))
            )

        # 다음 J2 웜스타트 준비
        prev_theta = theta_gs.copy()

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
        theta_gs = res["params"][0]
        ans_j = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=float(j2), reps=reps)
        circ_gs = circuit_from_ansatz(ans_j, theta_gs)

        scan["J2"].append(float(j2))
        scan["E0"].append(E0); scan["E1"].append(E1); scan["E2"].append(E2)
        for q in q_points:
            scan["Sq"][q].append(float(spin_structure_factor_estimator(circ_gs, pos, q)))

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

# === # 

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

# === # 

# ===== Demos (energies + iteration/cost convergence + depth sweeps) =====
# L=1
res_spin_L1 = demo_spin_L1(J1=1.0, J2=0.30, reps=2)

# === #

res_kmh_L1  = demo_kmh_L1(t=1.0, tp=0.2, lambda_SO=0.1, U=2.0, reps=2)

# === #

# ===== Spin-only J2 scans (run after demos) =====
scan_L1, ana_L1 = run_spin_only_L1(J1=1.0, reps=2)