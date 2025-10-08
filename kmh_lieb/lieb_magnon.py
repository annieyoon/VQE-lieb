### ======================= ### Imports
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
from typing import List, Tuple, Dict
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, SparsePauliOp, Pauli
from itertools import combinations
#%% [A] I/O helpers (CSV/JSON dump & plot-from-file)
import os, csv
import numpy as np
import random

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def _write_csv(path: str, header, rows):
    _ensure_dir(os.path.dirname(path) or '.')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        if header: w.writerow(header)
        w.writerows(rows)

# === Output directory resolver ===
def _resolve_out_dir(out_dir):
    """
    Resolve 'auto'/None to an exports folder derived from PAPERMILL_OUTPUT_PATH.
    If PAPERMILL_OUTPUT_PATH is unset, default to './exports'.
    """
    if out_dir is None or (isinstance(out_dir, str) and out_dir.lower() == 'auto'):
        output_nb = os.environ.get("PAPERMILL_OUTPUT_PATH")
        if output_nb:
            base, _ = os.path.splitext(output_nb)
            out_dir = base + "_exports"
        else:
            out_dir = "./exports"
    return out_dir


# === Additional CSV/IO helpers ===
def dump_Sq_grid_to_csv(Sq_grid, qxs, qys, out_path):
    """
    Save a 2D S(q) grid to CSV with q_x as columns and q_y as rows.
    """
    _ensure_dir(os.path.dirname(out_path) or '.')
    import pandas as _pd
    df = _pd.DataFrame(Sq_grid, index=qys, columns=qxs)
    df.to_csv(out_path)

def dump_seed_summary_to_csv(summary: dict, out_path: str):
    """
    Write a summary dictionary (key, val) to a simple CSV file.
    """
    _ensure_dir(os.path.dirname(out_path) or '.')
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['key', 'value'])
        for k, v in summary.items():
            w.writerow([k, v])

def dump_ED_ref_to_csv(ed: dict, out_path: str):
    """
    Write ED reference results (E0, error, etc.) to CSV, if present.
    """
    _ensure_dir(os.path.dirname(out_path) or '.')
    with open(out_path, 'w', newline='') as f:
        w = csv.writer(f)
        for k, v in ed.items():
            w.writerow([k, v])


# --- Seed control utility ---
def set_run_seed(seed: int):
    """
    Set both numpy and random module seeds for reproducibility.
    Returns the seed value.
    """
    np.random.seed(seed)
    random.seed(seed)
    return seed

def dump_scan_to_csv(scan, out_dir: str = "auto", tag: str = "scan"):
    out_dir = _resolve_out_dir(out_dir)
    _ensure_dir(out_dir)
    J2 = list(map(float, scan["J2"]))
    q_keys = list(scan["Sq"].keys())
    header = ["J2","E0","E1","E2"] + [f"Sq_{q}" for q in q_keys]
    rows = []
    for i in range(len(J2)):
        row = [J2[i], float(scan["E0"][i]), float(scan["E1"][i]), float(scan["E2"][i])]
        for q in q_keys: row.append(float(scan["Sq"][q][i]))
        rows.append(row)
    _write_csv(os.path.join(out_dir, f"scan_{tag}.csv"), header, rows)

def dump_chirality_to_csv(scan, out_dir: str = "auto", tag: str = "chi"):
    if "chi" not in scan: return
    out_dir = _resolve_out_dir(out_dir)
    _ensure_dir(out_dir)
    J2 = list(map(float, scan["J2"]))
    tris = list(scan["chi"].keys())
    header = ["J2"] + [f"chi_{t}" for t in tris] + ["chi_mean_abs"]
    rows = []
    for i in range(len(J2)):
        vals = [float(scan["chi"][t][i]) for t in tris]
        mean_abs = float(np.mean(np.abs(vals))) if len(vals)>0 else 0.0
        rows.append([J2[i]] + vals + [mean_abs])
    _write_csv(os.path.join(out_dir, f"chi_{tag}.csv"), header, rows)

def dump_meta_json(meta: dict, out_dir: str = "auto", tag: str = "meta"):
    out_dir = _resolve_out_dir(out_dir)
    _ensure_dir(out_dir)
    import json as _json
    with open(os.path.join(out_dir, f"meta_{tag}.json"), 'w') as f:
        _json.dump(meta, f, indent=2)

def dump_vqd_convergence_csv(res: dict, out_dir: str = "auto", tag: str = "conv"):
    out_dir = _resolve_out_dir(out_dir)
    # conv_{tag}_level{m}.csv  with columns: iter,E,cost,ov_0,...,ov_{m-1}
    _ensure_dir(out_dir)
    for m, hist in enumerate(res.get("hist", [])):
        E = list(map(float, hist.get("E", [])))
        C = list(map(float, hist.get("cost", [])))
        O = hist.get("overlaps", [])
        n_iter = max(len(E), len(C), len(O))
        header = ["iter","E","cost"] + [f"ov_{r}" for r in range(m)]
        rows = []
        for t in range(n_iter):
            e = E[t] if t < len(E) else ""
            c = C[t] if t < len(C) else ""
            ovs = O[t] if t < len(O) else []
            rows.append([t, e, c] + [float(ovs[r]) if r < len(ovs) else "" for r in range(m)])
        _write_csv(os.path.join(out_dir, f"conv_{tag}_level{m}.csv"), header, rows)

# ---- “파일만 읽어” 그리는 도우미 (재계산 없이 스타일 바꿔 쓰기) ----
def plot_scan_from_csv(csv_path: str, q_columns=None, title_prefix: str = None):
    import pandas as _pd
    df = _pd.read_csv(csv_path)
    J2 = df["J2"].values
    plt.figure(figsize=(11,4))
    plt.subplot(1,2,1)
    for col in ["E0","E1","E2"]:
        if col in df.columns: plt.plot(J2, df[col].values, '-o', label=col)
    plt.xlabel('J2'); plt.ylabel('Energy'); plt.legend()
    plt.title((title_prefix+" ") if title_prefix else '' + 'VQD energies vs J2')
    plt.subplot(1,2,2)
    if q_columns is None: q_columns = [c for c in df.columns if c.startswith('Sq_')]
    for col in q_columns:
        plt.plot(J2, df[col].values, '-o', label=col)
    plt.xlabel('J2'); plt.ylabel('S(q)'); plt.legend()
    plt.title((title_prefix+" ") if title_prefix else '' + 'Spin structure factors')
    plt.tight_layout(); plt.show()

def plot_chirality_from_csv(csv_path: str, which: str = 'mean', max_tris: int = 6, title: str = None):
    import pandas as _pd
    df = _pd.read_csv(csv_path)
    J2 = df['J2'].values
    if which == 'mean' and 'chi_mean_abs' in df.columns:
        plt.plot(J2, df['chi_mean_abs'].values, '-o')
        plt.xlabel('J2'); plt.ylabel(r'⟨|χ|⟩'); 
        if title: plt.title(title); plt.tight_layout(); plt.show(); return
    cols = [c for c in df.columns if c.startswith('chi_') and c != 'chi_mean_abs'][:max_tris]
    for c in cols: plt.plot(J2, df[c].values, '-o', label=c)
    plt.xlabel('J2'); plt.ylabel(r'χ'); 
    if title: plt.title(title)
    plt.legend(); plt.tight_layout(); plt.show()

def plot_heatmap_from_csv(csv_path: str, title: str = None, vmin=None, vmax=None, cmap='bwr'):
    import pandas as _pd
    df = _pd.read_csv(csv_path, index_col=0)
    mat = df.values
    plt.figure(figsize=(5,4))
    im = plt.imshow(mat, origin='lower', cmap=cmap, vmin=vmin, vmax=vmax)
    plt.colorbar(im)
    plt.xticks(range(len(df.columns)), df.columns, rotation=90)
    plt.yticks(range(len(df.index)), df.index)
    if title: plt.title(title)
    plt.tight_layout(); plt.show()
# === # 

def _sort_edge(a,b): 
    return (a,b) if a<b else (b,a)

### ======================= ### Lattice definitions (L1/L2/L4)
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

### ======================= ### Plotting helpers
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

# ======================= ### Hamiltonian builders (J1/J2 etc.)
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



# ---------- Optional: pure-spin Heisenberg J1-J2 on spins (1 qubit per site) ----------
def build_J1J2_spin_pauli(pos, edges, J1=1.0, J2=0.0, J2_mode: str = 'diag'):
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
    J1_h, J1_v, J2_dA, J2_dB = split_J_channels(pos, edges, J2_mode=J2_mode)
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
    return H, {"n_qubits": n, "NN": NN, "NNN": J2_pairs, "J2_mode": J2_mode}

# === # 

# ================== VQD Ansatz Builder: KMH + J1J2 hybrid (JW mapping) ==================
# Works with your lieb_L1/L2/L4 (pos, edges). No exotic imports used.


### ======================= ### Ansatz groups + Pauli expansion
def build_J1J2_groups(pos, edges, J1=0.0, J2=0.0, J2_mode: str = 'diag'):
    sites = sorted(pos.keys()); n = len(sites)
    site_idx = {i: idx for idx,i in enumerate(sites)}
    NN = sorted({_sort_edge(u,v) for u,v in edges})
    J1_h, J1_v, J2_dA, J2_dB = split_J_channels(pos, edges, J2_mode=J2_mode)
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
        for (a,b) in J2_pairs:  # 대각 NNN만
            for ax in 'XYZ':
                groups['J2'].append((twoq_axis(a,b,ax), J2/4))
    meta={"n_qubits": n, "site_index": site_idx, "NN": NN, "NNN": J2_pairs, "J2_mode": J2_mode}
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
def split_J_channels(pos, edges, J2_mode: str = 'diag'):
    """
    Return dict-like channel splits for spin couplings:
      - J1_h: horizontal NN edges
      - J1_v: vertical   NN edges
      - J2_dA: NNN diagonals with slope +1 (↗︎/↙︎)
      - J2_dB: NNN diagonals with slope -1 (↖︎/↘︎)
    Notes:
      * For Lieb geometry, some length-2 paths are straight (±2,0)/(0,±2).
        If J2_mode='diag', include only diagonal (±1,±1).
        If J2_mode='two_step_all', include diagonal and straight two-step pairs.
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

        if J2_mode == 'diag':
            # include only diagonal (±1,±1)
            if abs(dx) == abs(dy) and dy != 0:
                slope = 1 if dy * dx > 0 else -1
                if slope == +1:
                    J2_dA.add((i, j))
                else:
                    J2_dB.add((i, j))

        elif J2_mode == 'two_step_all':
            # include all graph-distance-2 pairs: diagonal and straight two-step
            if (abs(dx), abs(dy)) in [(1, 1), (2, 0), (0, 2)]:
                if abs(dx) == abs(dy) and dy != 0:
                    slope = 1 if dy * dx > 0 else -1
                    if slope == +1:
                        J2_dA.add((i, j))
                    else:
                        J2_dB.add((i, j))
                else:
                    # straight two-step; group arbitrarily into J2_dA
                    J2_dA.add((i, j))
        else:
            raise ValueError(f"Unknown J2_mode: {J2_mode}")

    return sorted(J1_h), sorted(J1_v), sorted(J2_dA), sorted(J2_dB)


# ---------- helper: list oriented triangles for scalar chirality (uses J2 diagonals) ----------
def find_chiral_triangles(pos, edges, J2_mode: str = 'diag'):
    """
    Return a sorted list of *oriented* triangles (i,j,k) suitable for
    χ_{ijk} = ⟨ S_i · (S_j × S_k) ⟩ measurement.

    We build triangles consisting of two NN edges and one diagonal NNN (from J2_mode='diag').
    Orientation is chosen to have positive signed area so that chirality sign is consistent.
    """
    # NN and NNN path map
    NN = { _sort_edge(*e) for e in edges }
    NNN, nnn_paths = find_NNN_pairs(edges)

    # Keep only diagonal NNN pairs from the J2 split (two-step straight pairs do not form triangles)
    _, _, J2_dA, J2_dB = split_J_channels(pos, edges, J2_mode=J2_mode)
    diag_pairs = set(J2_dA) | set(J2_dB)

    def orient(i, j, k):
        (xi, yi), (xj, yj), (xk, yk) = pos[i], pos[j], pos[k]
        area = (xj - xi) * (yk - yi) - (xk - xi) * (yj - yi)
        if area > 0:
            return (i, j, k)
        elif area < 0:
            return (k, j, i)  # flip to make area positive
        else:
            return None  # collinear / degenerate (shouldn't happen on our grid)

    seen = set()
    tris = []
    for (a, b) in diag_pairs:
        key = _sort_edge(a, b)
        commons = nnn_paths.get(key, set())
        for j in commons:
            if _sort_edge(a, j) in NN and _sort_edge(j, b) in NN:
                tri = orient(a, j, b)
                if tri is None:
                    continue
                # de-duplicate by unordered set of vertices
                ukey = tuple(sorted(tri))
                if ukey in seen:
                    continue
                seen.add(ukey)
                tris.append(tri)
    # stable order for reproducibility
    return sorted(tris)


### ======================= ### Symmetric ansatz (spin-only)
class SpinJ1J2SymAnsatz:
    """
    Spin-only variational ansatz that respects basic lattice symmetries while
    increasing expressibility vs a single-θ block:
      Per round:  [J1_h(θ_h)] → [J1_v(θ_v)] → [J2_dA(θ_a)] → [J2_dB(θ_b)]
    Each block implements ∏ exp(-i θ * (J/4) * (XX+YY+ZZ)) over its channel pairs.
    """
    def __init__(self, pos, edges, J1=1.0, J2=0.0, reps=2, J2_mode: str = 'diag', seed_type: str = 'triad'):
        self.pos, self.edges = pos, edges
        self.reps = int(reps)
        sites = sorted(pos.keys())
        self.n_qubits = len(sites)
        self.site_index = {i: k for k, i in enumerate(sites)}
        self.J1, self.J2 = float(J1), float(J2)

        # split channels
        self.J1_h, self.J1_v, self.J2_dA, self.J2_dB = split_J_channels(pos, edges, J2_mode=J2_mode)
        self.J2_mode = J2_mode
        self.seed_type = seed_type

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
# === #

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


# ---- Overlap with previously found eigenstates (for VQD deflation) ----
def overlaps_squared(sv: Statevector, prev_states: List[Statevector]) -> List[float]:
    vals = []
    psi = sv.data
    for phi in prev_states:
        amp = np.vdot(phi.data, psi)   # <phi|psi>
        vals.append(float(np.abs(amp)**2))
    return vals

# ---- Spin-1/2 operators on 1 qubit/site (Heisenberg space) ----
### ======================= ### Seed circuits (triad/dimer/hybrid)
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
        # Use (x+y) % 2 parity to create proper antiferromagnetic Néel state
        # This respects the bipartite structure of the Lieb lattice
        for site in pos.keys():
            x, y = pos[site]
            if (x + y) % 2 == 1:  # Apply X to odd parity sites
                qc.x(site)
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

# === Additional seed builders ===

def build_dimer_seed_circuit(pos, matching='horizontal_first', base='neel', phi=0.25*np.pi):
    """
    Construct a spin-only seed circuit using perfect dimer matching (2-site Heisenberg entanglers).
    matching: strategy for pairing sites ('horizontal_first','vertical_first','mixed').
    base: 'neel' or 'none'.
    phi: entangler angle per dimer.
    """
    n_sites = len(pos)
    qc = QuantumCircuit(n_sites, name="dimer_seed")

    # Base Neel state
    if base == 'neel':
        # Use (x+y) % 2 parity to create proper antiferromagnetic Néel state
        for site in pos.keys():
            x, y = pos[site]
            if (x + y) % 2 == 1:
                qc.x(site)

    # Simple matching heuristic: pair adjacent sites along x first
    sites_sorted = sorted(pos.keys())
    paired = set()
    pairs = []
    if matching.startswith('horizontal'):
        # pair consecutive indices if adjacent horizontally
        for i in sites_sorted:
            if i in paired: continue
            for j in sites_sorted:
                if j in paired or j==i: continue
                (xi,yi),(xj,yj) = pos[i],pos[j]
                if yi==yj and abs(xi-xj)==1:
                    pairs.append((i,j)); paired.update([i,j]); break
    # fallback: any remaining sites pair arbitrarily
    rem = [i for i in sites_sorted if i not in paired]
    for a,b in zip(rem[::2], rem[1::2]):
        pairs.append((a,b))

    def apply_pair(i_site_id,j_site_id,phi):
        for ax in 'XYZ':
            lbl = _pauli_label_twoq(n_sites,i_site_id,j_site_id,ax)
            evolve_pauli_string(qc,lbl,phi/4.0)
    for (i,j) in pairs:
        apply_pair(i,j,phi)
    return qc

def build_hybrid_seed_circuit(pos, edges,
        Delta=1.0, phi_total=np.pi/2, pick='ground',
        leftover_matching='dimer', base='neel'):
    """
    Hybrid triad+dimer seed: use triad entanglers first, then cover leftover sites with dimers.
    """
    triads, leftovers = triads_tilingA_centered(pos)
    n_sites = len(pos)
    qc = QuantumCircuit(n_sites, name="hybrid_seed")

    if base == 'neel':
        # Use (x+y) % 2 parity to create proper antiferromagnetic Néel state
        for site in pos.keys():
            x, y = pos[site]
            if (x + y) % 2 == 1:
                qc.x(site)

    # triad entanglers
    _, v = triad_tb_eigvec(Delta=Delta,pick=pick)
    w1,wc,w2 = [float(x) for x in v]
    denom = abs(w1*wc)+abs(w2*wc)
    a1 = 0 if denom==0 else np.sign(w1*wc)*phi_total*(abs(w1*wc)/denom)
    a2 = 0 if denom==0 else np.sign(w2*wc)*phi_total*(abs(w2*wc)/denom)
    for (leg1,center,leg2) in triads:
        for ax in 'XYZ':
            lbl1=_pauli_label_twoq(n_sites,leg1,center,ax)
            evolve_pauli_string(qc,lbl1,a1/4.0)
            lbl2=_pauli_label_twoq(n_sites,leg2,center,ax)
            evolve_pauli_string(qc,lbl2,a2/4.0)

    # leftover dimers
    rem=leftovers
    if leftover_matching=='dimer':
        for a,b in zip(rem[::2],rem[1::2]):
            for ax in 'XYZ':
                lbl=_pauli_label_twoq(n_sites,a,b,ax)
                evolve_pauli_string(qc,lbl,0.25*np.pi/4.0)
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
    return None

def get_seed_circuit(ansatz, seed_type=None):
    if seed_type is None:
        seed_type = getattr(ansatz, 'seed_type', 'triad')

    # Build a stable cache key and return cached seed if available
    key = (_seed_key(ansatz), seed_type)
    if key in _SEED_CACHE:
        return _SEED_CACHE[key]

    if getattr(ansatz, 'spin_only_flag', False):
        if seed_type=='triad':
            seed = build_tri_seed_circuit_tbweighted(
                ansatz.pos,getattr(ansatz,'edges',[]),
                Delta=1.0,phi_total=np.pi/2,pick='ground',
                leftover_mode='none',base='neel')
        elif seed_type=='dimer':
            seed = build_dimer_seed_circuit(ansatz.pos, base='neel')
        elif seed_type=='hybrid':
            seed = build_hybrid_seed_circuit(ansatz.pos,getattr(ansatz,'edges',[]), base='neel')
        else:
            raise ValueError("Unknown seed_type")
    else:
        seed = QuantumCircuit(ansatz.n_qubits)

    _SEED_CACHE[key] = seed
    return seed

# ---- Build state from ansatz parameters ----
def state_from_ansatz(ansatz, thetas):
    circ = ansatz.build(thetas)
    seed = get_seed_circuit(ansatz, getattr(ansatz, 'seed_type', 'triad'))
    if seed.num_qubits != circ.num_qubits:
        raise ValueError("Seed qubit mismatch")
    full = seed.compose(circ)
    return Statevector.from_label('0'*full.num_qubits).evolve(full)

# === # 

# --- 기대값 빠른 경로: SparsePauliOp를 statevector에 직접 넣기 ---
def expval_state_sparse(state: Statevector, H: SparsePauliOp) -> float:
    # 내부에서 벡터화된 방식으로 처리되어 파울리별 루프보다 훨씬 빠릅니다.
    return float(np.real(state.expectation_value(H)))

# === #
### ======================= ### VQD solvers (single/restarts/auto)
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
            E  = expval_state_sparse(sv, H)     # ⟨H⟩ 빠른 경로
            ovs = overlaps_squared(sv, prev_states)
            val = E + beta * sum(ovs)

            # ★ 히스토리 기록(그래프용)
            hist["cost"].append(val)
            hist["E"].append(E)
            hist["overlaps"].append(ovs)
            return val

        x0 = init_theta.copy()
        opt = minimize(cost_fn, x0, method=method,
                       options={"maxiter": maxiter, "disp": False})

        theta_opt = np.asarray(opt.x, dtype=float)
        sv_opt = state_from_ansatz(ansatz, theta_opt)
        E_opt  = expval_state_sparse(sv_opt, H)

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
            sv = state_from_ansatz(ansatz, np.asarray(theta, float))
            E  = expval_state_sparse(sv, H)  # ★ 변경
            ovs = overlaps_squared(sv, prev_states)
            val = E + beta_current * sum(ovs)
            hist["cost"].append(val); hist["E"].append(E); hist["overlaps"].append(ovs)
            return val

        opt = minimize(cost_fn, x0, method=method, options={"maxiter": maxiter, "disp": False})
        theta_opt = np.asarray(opt.x, float)
        sv_opt = state_from_ansatz(ansatz, theta_opt)
        E_opt  = expval_state_sparse(sv_opt, H)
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

def vqd_auto(ansatz, H, k_levels=3, *,
             spin_defaults=(dict(beta=30.0, maxiter=500, method="Nelder-Mead", n_restarts=6),
                            dict(beta=30.0, maxiter=500, method="Nelder-Mead")),
             use_restarts=True, verbose=True):
    """
    편의 래퍼:
      - spin-only ansatz  → spin_defaults (restarts / single-start 설정)
    use_restarts=False 로 두면 단일 시작 VQD(vqd_solve)로 동작.
    """
    is_spin = getattr(ansatz, 'spin_only_flag', False)
    if use_restarts:
        kwargs = spin_defaults[0]
        return vqd_solve_restarts(ansatz, H, k_levels=k_levels, verbose=verbose, **kwargs)
    else:
        kwargs = spin_defaults[1]
        return vqd_solve(ansatz, H, k_levels=k_levels, verbose=verbose, **kwargs)


### ======================= ### J2 sweep / continuation
def continuation_scan_J2(pos, edges, J1=1.0, J2_grid=np.linspace(0,0.6,13), reps=2,
                         beta=30.0, maxiter=400, n_restarts=4, method="Nelder-Mead",
                         k_levels=3, verbose=False, J2_mode: str = 'diag', seed_type: str = 'triad'):
    """
    J2 연속 스캔(웜스타트):
      - 첫 J2는 평소대로 restarts
      - 그 다음 J2는 이전 θ를 warm-start로 한 번 빠르게 예열 후 restarts
    반환: [(J2, res_dict), ...]
    """
    results = []
    prev_theta = None

    for j2 in J2_grid:
        ans = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=j2, reps=reps, J2_mode=J2_mode, seed_type=seed_type)
        Hs, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=j2, J2_mode=J2_mode)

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

# === #

# --- Convergence plotting helpers (iteration-wise energy/cost and depth sweep) ---

### ======================= ### Convergence + depth sweep plotting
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

# === #

### ======================= ### Observables (S^2, chirality, Sq, bonds, etc.)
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

# === #
# (A) Scalar chirality  χ_{ijk} = < S_i · (S_j × S_k) >
#     Implementation note: S^α = (1/2) σ^α, so each 3-spin term carries 1/8 factor.
_CHIRALITY_CACHE = {}  # key: (tuple(sorted(pos.items())), tuple(sorted((i,j,k)))) → prepared (pauli_list, coeffs)

_LEVI3 = {
    ('X','Y','Z'): +1, ('Y','Z','X'): +1, ('Z','X','Y'): +1,
    ('Z','Y','X'): -1, ('Y','X','Z'): -1, ('X','Z','Y'): -1,
}

def _prep_chirality_prepared(pos, i, j, k, coeff: float = 1.0):
    key = (tuple(sorted(pos.items())), tuple(sorted((i, j, k))))
    if key in _CHIRALITY_CACHE:
        return _CHIRALITY_CACHE[key]

    sites = sorted(pos.keys())
    n = len(sites)
    site_index = {s: idx for idx, s in enumerate(sites)}
    a = site_index[i]; b = site_index[j]; c = site_index[k]

    def label3(ax_i, ax_j, ax_k):
        s = ['I'] * n
        s[n-1-a] = ax_i; s[n-1-b] = ax_j; s[n-1-c] = ax_k
        return ''.join(s)

    terms = []
    # χ = sum_{αβγ} ε_{αβγ} S_i^α S_j^β S_k^γ  with S=(1/2)σ → coefficient (coeff/8)*ε
    for axes, eps in _LEVI3.items():
        ax_i, ax_j, ax_k = axes
        terms.append((label3(ax_i, ax_j, ax_k), coeff * (eps/8.0)))

    H = SparsePauliOp.from_list(terms).simplify()
    prepared = prep_expval(H)
    _CHIRALITY_CACHE[key] = prepared
    return prepared


def measure_chirality(state: Statevector, pos, triples):
    """Return {(i,j,k): <χ_{ijk}>} for given oriented triples.
    Note: Orientation matters; provide (i,j,k) following the desired loop orientation.
    """
    out = {}
    for (i, j, k) in triples:
        prepared = _prep_chirality_prepared(pos, i, j, k)
        out[(i, j, k)] = expval_from_prepared(state, prepared)
    return out

# === #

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


# === #
# (B) Dimer / VBS observables

def bond_energy_map(state: Statevector, pos, pairs):
    """Compute B_{ij} = <S_i·S_j> over given pairs. Returns {(i,j): value} with (i<j)."""
    # Reuse the cached two-spin machinery
    pairs_std = [(_sort_edge(i, j)) for (i, j) in pairs]
    vals = measure_SdotS_pairs(state, pos, pairs_std)
    return vals


def bond_structure_factor(bond_map: Dict[tuple, float], pos, qvec):
    """D(q) = Σ_{a,b} e^{iq·(r_a - r_b)} (B_a - \bar B)(B_b - \bar B), with r_a bond centers.
    bond_map keys are (i,j) with i<j.
    """
    # Bond centers
    centers = {}
    for (i, j), Bij in bond_map.items():
        ri = np.array(pos[i], float); rj = np.array(pos[j], float)
        centers[(i, j)] = 0.5 * (ri + rj)

    Bvals = np.array(list(bond_map.values()), float)
    Bbar = float(np.mean(Bvals)) if len(Bvals) > 0 else 0.0

    pairs = list(bond_map.keys())
    val = 0.0 + 0.0j
    q = np.array(qvec, float)
    for a in pairs:
        for b in pairs:
            phase = np.exp(1j * np.dot(q, centers[a] - centers[b]))
            val += phase * (bond_map[a] - Bbar) * (bond_map[b] - Bbar)
    return float(np.real(val))


# === #
# (C) Full S(q) grid and heatmap

def spin_structure_factor_grid(state: Statevector, pos, qxs, qys):
    """Return 2D array G[qy_idx, qx_idx] = S(qx,qy)."""
    qxs = np.asarray(qxs, float); qys = np.asarray(qys, float)
    grid = np.zeros((len(qys), len(qxs)), dtype=float)
    for iy, qy in enumerate(qys):
        for ix, qx in enumerate(qxs):
            grid[iy, ix] = spin_structure_factor(state, pos, (qx, qy))
    return grid


def plot_Sq_heatmap(Sq_grid: np.ndarray, qxs, qys, title: str = None):
    plt.figure(figsize=(4.5, 4))
    extent = [float(qxs[0]), float(qxs[-1]), float(qys[0]), float(qys[-1])]
    plt.imshow(Sq_grid, origin='lower', extent=extent, aspect='auto')
    plt.xlabel('q_x'); plt.ylabel('q_y')
    if title: plt.title(title)
    plt.colorbar(label='S(q)')
    plt.tight_layout(); plt.show()

# ===== Demo wrapper (no auto-exec): L=1 spin J1–J2 energies + convergence =====
### ======================= ### Demo: small L runs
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
# Total spin S^2 operator and ED helpers (for small lattices) + seed performance suite

### ======================= ### Seed evaluation (ED overlap, S^2, etc.)
_S2OP_CACHE = {}

def build_total_S2_operator(pos) -> SparsePauliOp:
    """Build S^2 = Σ_i S_i^2 + 2 Σ_{i<j} S_i·S_j with S_i^2=3/4.
    Returns a SparsePauliOp suitable for expectation on Statevector.
    """
    key = (tuple(sorted(pos.items())))
    if key in _S2OP_CACHE:
        return _S2OP_CACHE[key]
    sites = sorted(pos.keys())
    n = len(sites)
    # constant term Σ_i S_i^2 = (3/4) * N * I
    const = 0.75 * n
    Iop = SparsePauliOp.from_list([( 'I'*n, const )])
    # pairwise 2 * S_i·S_j
    terms = [('I'*n, const)]  # start with the constant; will be simplified
    for idx_i, i in enumerate(sites):
        for j in sites[idx_i+1:]:
            Sdot = SdotS_operator(pos, i, j, coeff=2.0)  # 2 * S_i·S_j
            # merge by concatenating lists; final simplify below
            for lbl, c in zip(Sdot.paulis.to_labels(), Sdot.coeffs):
                terms.append((lbl, float(np.real(c))))
    S2 = SparsePauliOp.from_list(terms).simplify()
    _S2OP_CACHE[key] = S2
    return S2

def total_S2_expectation(state: Statevector, pos) -> float:
    """Compute ⟨S^2⟩ for a given state and layout pos."""
    S2 = build_total_S2_operator(pos)
    return float(np.real(state.expectation_value(S2)))


def exact_lowest_k(H: SparsePauliOp, k: int = 1, max_qubits: int = 12):
    """Return (evals[:k], evecs[:k]) for small systems using dense ED.
    evecs are returned as numpy arrays (not Statevector) with shape (2^n,).
    """
    n = H.num_qubits
    if n > max_qubits:
        raise ValueError(f"ED aborted: {n} qubits exceeds safe limit {max_qubits}.")
    M = H.to_matrix()
    w, V = np.linalg.eigh(M)  # dense; OK for small n
    idx = np.argsort(np.real(w))
    w = np.real(w[idx])
    V = V[:, idx]
    return w[:k], [V[:,i] for i in range(k)]


def seed_initial_state(ansatz, seed_type: str = 'triad') -> Statevector:
    """Build the zero-parameter ansatz state with the requested seed_type explicitly.
    Avoids dependence on global defaults so notebooks can compare seeds cleanly.
    """
    thetas = np.zeros(ansatz.num_parameters(), dtype=float)
    circ = ansatz.build(thetas)
    seed = get_seed_circuit(ansatz, seed_type=seed_type)
    full = seed.compose(circ)
    return Statevector.from_label('0'*full.num_qubits).evolve(full)


def evaluate_seed_family(pos, edges, *, J1=1.0, J2=0.0, reps_list=(1,2),
                         seed_types=('triad','dimer','hybrid'),
                         beta=20.0, maxiter=200, method='Nelder-Mead', n_restarts=4,
                         k_levels=3, ed_max_qubits=12) -> Dict:
    """
    For small Lieb clusters (e.g., L=1,2), compare seed strategies by:
      - ED overlap with ground state (initial, and after optimization for each reps)
      - ⟨S^2⟩ (initial, optimized)
      - Energy convergence (E0,E1,...) vs reps
    Returns a nested dict suitable for table/plot in notebooks.
    """
    out = {}
    # Build Hamiltonian once per (J1,J2)
    H, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    # ED ground state (if feasible)
    ed = None
    try:
        evals, evecs = exact_lowest_k(H, k=1, max_qubits=ed_max_qubits)
        ed = {'E0': float(evals[0]), 'psi0': evecs[0]}
    except Exception as e:
        ed = {'E0': None, 'psi0': None, 'error': str(e)}

    for st in seed_types:
        entry = {'initial': {}, 'optimized': {}, 'reps': {}}
        # Initial (θ=0) metrics
        ans0 = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=min(reps_list) if len(reps_list)>0 else 1, seed_type=st)
        psi0 = seed_initial_state(ans0, seed_type=st)
        E_init = float(np.real(psi0.expectation_value(H)))
        S2_init = total_S2_expectation(psi0, pos)
        ov_init = None
        if ed and ed['psi0'] is not None:
            ov_init = float(np.abs(np.vdot(ed['psi0'], psi0.data))**2)
        entry['initial'] = {'E': E_init, 'S2': S2_init, 'overlap_ED': ov_init}

        # reps sweep
        E_levels_by_reps = {}
        opt_snapshots = {}
        for p in reps_list:
            ans = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=int(p), seed_type=st)
            # Run VQD (multi-start for robustness, limited iters for notebooks)
            res = vqd_solve_restarts(ans, H, k_levels=k_levels,
                                     beta=beta, maxiter=maxiter,
                                     method=method, n_restarts=n_restarts, verbose=False)
            E_levels_by_reps[int(p)] = [float(e) for e in res['energies'][:k_levels]]
            # Ground-state optimized metrics
            psi_opt = res['states'][0]
            E_opt = float(np.real(psi_opt.expectation_value(H)))
            S2_opt = total_S2_expectation(psi_opt, pos)
            ov_opt = None
            if ed and ed['psi0'] is not None:
                ov_opt = float(np.abs(np.vdot(ed['psi0'], psi_opt.data))**2)
            opt_snapshots[int(p)] = {'E': E_opt, 'S2': S2_opt, 'overlap_ED': ov_opt}

        entry['reps'] = {'E_levels': E_levels_by_reps}
        # Pick the largest reps as the 'optimized' summary
        if len(reps_list)>0:
            pmax = int(max(reps_list))
            entry['optimized'] = opt_snapshots[pmax]
        else:
            entry['optimized'] = opt_snapshots

        out[st] = entry
    # Attach ED meta for reference
    out['_ED'] = ed
    return out


def summarize_seed_evaluation(eval_dict: Dict) -> Dict:
    """Produce a lightweight summary table (dict) from evaluate_seed_family output."""
    summary = {}
    for st, entry in eval_dict.items():
        if st == '_ED':
            continue
        ini = entry['initial']; opt = entry['optimized']
        summary[st] = {
            'E_init': ini.get('E', None), 'S2_init': ini.get('S2', None), 'ov_init': ini.get('overlap_ED', None),
            'E_opt': opt.get('E', None),  'S2_opt': opt.get('S2', None),  'ov_opt': opt.get('overlap_ED', None),
        }
    return summary

# ==== (A) Spin-only J1–J2 scan helper ====
### ======================= ### Spin-only scan + phase analysis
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

# (D) Rényi-2 entropy for a qubit subset (Statevector backend)

### ======================= ### Entanglement measures
def renyi2_entropy(state: Statevector, subset: List[int]):
    """S2(A) = -log Tr[ rho_A^2 ]. subset: list of qubit indices kept in A."""
    from qiskit.quantum_info import DensityMatrix
    n = state.num_qubits
    keep = sorted(set(int(q) for q in subset))
    trace_out = [q for q in range(n) if q not in keep]
    rhoA = DensityMatrix(state).partial_trace(trace_out)
    M = rhoA.data
    purity = float(np.real(np.trace(M @ M)))
    # guard numerical issues
    purity = min(max(purity, 1e-16), 1.0)
    return float(-np.log(purity))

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
                                  q_points=((np.pi, np.pi), (np.pi, 0.0), (0.0, np.pi)),
                                  J2_mode: str = 'diag',
                                  seed_type: str = 'triad',
                                  chi_triples: list = None):
    """
    Warm-started J2 sweep with caching.
    Uses `continuation_scan_J2` to reuse previous-theta between consecutive J2,
    and caches the whole scan so we don't recompute on subsequent calls.

    Returns (scan_dict, analysis_dict).
    """
    if J2_list is None:
        J2_list = np.linspace(0.0, 0.6, 13)
    J2_list = np.asarray(J2_list, float)
    chi_key = None if chi_triples is None else tuple(tuple(map(int, t)) for t in chi_triples)
    cache_key = (name,
                 tuple(np.round(J2_list, 12)),
                 int(reps), float(J1),
                 float(beta), int(maxiter), int(n_restarts),
                 method, J2_mode, seed_type,
                 tuple(tuple(map(float, q)) for q in q_points),
                 chi_key)
    if cache_key in _SPIN_SCAN_CACHE:
        return _SPIN_SCAN_CACHE[cache_key]

    # Run a warm-started sweep (does restarts per J2 internally)
    res_list = continuation_scan_J2(pos, edges,
                                J1=J1, J2_grid=J2_list, reps=reps,
                                beta=beta, maxiter=maxiter,
                                n_restarts=n_restarts, method=method,
                                k_levels=3, verbose=False,
                                J2_mode=J2_mode, seed_type=seed_type)

    # Convert to compact 'scan' dict and compute S(q) only once per J2 (ground state)
    scan = {"J2": [], "E0": [], "E1": [], "E2": [], "Sq": {q: [] for q in q_points}}
    if chi_triples is not None:
        scan["chi"] = {t: [] for t in chi_triples}
    for (j2, res) in res_list:
        E0, E1, E2 = [float(e) for e in res["energies"][:3]]
        gs = res["states"][0]
        scan["J2"].append(float(j2))
        scan["E0"].append(E0); scan["E1"].append(E1); scan["E2"].append(E2)
        for q in q_points:
            scan["Sq"][q].append(float(spin_structure_factor(gs, pos, q)))
        if chi_triples is not None:
            chi_vals = measure_chirality(gs, pos, chi_triples)
            for t in chi_triples:
                scan["chi"][t].append(float(chi_vals[t]))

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
                         q_points=((np.pi, np.pi), (np.pi, 0.0), (0.0, np.pi)),
                         J2_mode: str = 'diag',
                         seed_type: str = 'triad'):
    scan, analysis = spin_scan_continuation_cached(
    name, pos, edges,
    J1=J1, J2_list=J2_list, reps=reps,
    beta=beta, maxiter=maxiter,
    n_restarts=n_restarts, method=method,
    q_points=q_points, J2_mode=J2_mode, seed_type=seed_type
    )
    plot_spin_scan(scan)
    plot_phase_indicators(scan, analysis, title=f"{name} spin-only phase indicators")
    return scan, analysis

# === #

def run_spin_only_L1(J1=1.0, J2_list=None, reps=2, beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead", J2_mode: str = 'diag', seed_type: str = 'triad'):
    return run_spin_scan_single("L=1", pos1, E1, J1=J1, J2_list=J2_list, reps=reps, beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method, J2_mode=J2_mode, seed_type=seed_type)

def run_spin_only_L2(J1=1.0, J2_list=None, reps=2, beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead", J2_mode: str = 'diag', seed_type: str = 'triad'):
    return run_spin_scan_single("L=2", pos2, E2, J1=J1, J2_list=J2_list, reps=reps, beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method, J2_mode=J2_mode, seed_type=seed_type)

def run_spin_only_L4(J1=1.0, J2_list=None, reps=2, beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead", J2_mode: str = 'diag', seed_type: str = 'triad'):
    return run_spin_scan_single("L=4", pos4, E4, J1=J1, J2_list=J2_list, reps=reps, beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method, J2_mode=J2_mode, seed_type=seed_type)

# ==== #

def run_and_plot_lattices_spin(lattices: List[Tuple[str, Dict[int, Tuple[float,float]], List[Tuple[int,int]]]], *,
                               J1: float = 1.0, J2_list: np.ndarray = None, reps: int = 2, beta: float = 30.0,
                               maxiter: int = 500, n_restarts: int = 8, method: str = "Nelder-Mead",
                               J2_mode: str = 'diag', seed_type: str = 'triad'):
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
            beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method,
            J2_mode=J2_mode, seed_type=seed_type
        )
        # Plots
        plot_spin_scan(scan)
        plot_phase_indicators(scan, analysis, title=f"{name} spin-only phase indicators")
        out[name] = {"scan": scan, "analysis": analysis}
    return out

# ==== #

### ======================= ### Scaling / multi-L scan + extrapolation
# ==== Scaling/scan helpers ====
import json

def run_multi_L_scan(lattices, *, J1=1.0, J2_list=None, reps=2,
                     beta=30.0, maxiter=500, n_restarts=8, method="Nelder-Mead",
                     J2_mode='diag', seed_type: str = 'triad', obs_flags=('Sq',)):
    """
    Run spin_scan_continuation_cached for a list of lattices [(name, pos, edges), ...].
    obs_flags: tuple of observable strings to extract (currently only 'Sq' supported).
    Returns dict: name -> {'scan':..., 'analysis':..., 'obs':...}
    """
    out = {}
    for (name, pos, edges) in lattices:
        # Prepare optional chirality triangles if requested
        chi_tris = None
        if 'chirality' in obs_flags:
            chi_tris = find_chiral_triangles(pos, edges, J2_mode=J2_mode)

        scan, analysis = spin_scan_continuation_cached(
            name, pos, edges,
            J1=J1, J2_list=J2_list, reps=reps,
            beta=beta, maxiter=maxiter,
            n_restarts=n_restarts, method=method,
            J2_mode=J2_mode, seed_type=seed_type,
            chi_triples=chi_tris
        )
        obs = {}
        if 'Sq' in obs_flags:
            obs['Sq'] = scan['Sq']
        if 'chirality' in obs_flags and 'chi' in scan:
            obs['chi'] = scan['chi']
        out[name] = {'scan': scan, 'analysis': analysis, 'obs': obs}
    return out

def finite_size_extrapolation(points, L_values, kind='linear_1_over_L'):
    """
    Simple linear extrapolation in 1/L or 1/L^2.
    points: dict mapping name -> value
    L_values: dict mapping name -> L (linear size)
    kind: 'linear_1_over_L' or 'linear_1_over_L2'
    Returns dict with keys: x, y, fit, x0
    """
    import numpy as np
    Ls = np.array([L_values[name] for name in points])
    xs = 1.0/Ls if kind=='linear_1_over_L' else 1.0/(Ls**2)
    ys = np.array([points[name] for name in points])
    coeffs = np.polyfit(xs, ys, 1)
    fit = np.poly1d(coeffs)
    x0 = fit(0.0)
    return {'x':xs, 'y':ys, 'fit':coeffs, 'x0':x0}

def sweep_depth_observables(build_ansatz_fn, build_H_fn, reps_list,
                            obs_fns, *, k_levels=3,
                            beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6,
                            warm_start=True):
    """
    Like sweep_depth_energy, but generalized to arbitrary observables (obs_fns: dict of name->fn).
    Returns dict: obs_name -> [values for each reps], plus 'E' for energies.
    """
    results = {obs: [] for obs in obs_fns}
    results['E'] = [[] for _ in range(k_levels)]
    prev_params = None
    for p in reps_list:
        ans = build_ansatz_fn(p)
        H = build_H_fn()
        if warm_start and prev_params is not None and len(prev_params)<=ans.num_parameters():
            import numpy as np
            init_theta = np.pad(prev_params,(0,ans.num_parameters()-len(prev_params)))
            res = vqd_solve(ans,H,k_levels=k_levels,init_theta=init_theta,
                            beta=beta,maxiter=maxiter,method=method,verbose=False)
        else:
            res = vqd_solve_restarts(ans,H,k_levels=k_levels,
                                     beta=beta,maxiter=maxiter,method=method,
                                     n_restarts=n_restarts,verbose=False)
        for m,E in enumerate(res['energies']):
            results['E'][m].append(E)
        gs = res['states'][0]
        for obs,fn in obs_fns.items():
            results[obs].append(fn(gs))
        prev_params = res['params'][0]
    return results

def compare_definitions(lattices,J2_list,*,modes=('diag','two_step_all'),
                        reps=2,**kwargs):
    """
    Compare J2_mode definitions across different modes for given lattices.
    Returns dict: mode -> run_multi_L_scan(lattices, J2_mode=mode, ...)
    """
    out={}
    for mode in modes:
        out[mode]=run_multi_L_scan(lattices,J2_list=J2_list,reps=reps,J2_mode=mode,**kwargs)
    return out

def save_scan_bundle(path,name,scan,analysis,obs=None,meta=None):
    """
    Save scan, analysis, obs, meta as a JSON bundle to file.
    """
    bundle={'name':name,'scan':scan,'analysis':analysis}
    if obs is not None: bundle['obs']=obs
    if meta is not None: bundle['meta']=meta
    with open(path,'w') as f: json.dump(bundle,f,indent=2)

#%% [C] Spin-correlation matrices (for heatmaps) + CSV dump
def corr_matrix_SdotS(state, pos):
    sites = sorted(pos.keys()); n = len(sites)
    M = np.zeros((n, n), dtype=float)
    cache = {}
    for a_i, i in enumerate(sites):
        for b_j, j in enumerate(sites[a_i:], start=a_i):
            key = (i, j) if i <= j else (j, i)
            if key not in cache:
                prepared = _prep_SdotS_prepared(pos, key[0], key[1])
                cache[key] = expval_from_prepared(state, prepared)
            val = float(cache[key])
            M[a_i, b_j] = val; M[b_j, a_i] = val
    return M, sites

def corr_matrix_SzSz(state, pos):
    sites = sorted(pos.keys()); n = len(sites)
    M = np.zeros((n, n), dtype=float)
    # diagonal: <S_i^z S_i^z> = 1/4
    for a_i, i in enumerate(sites):
        for b_j, j in enumerate(sites):
            if i == j:
                M[a_i, b_j] = 0.25
            else:
                lbl = _pauli_label_twoq(n=len(sites), i_site=sites.index(i), j_site=sites.index(j), axis='Z')
                op = SparsePauliOp.from_list([(lbl, 0.25)])
                M[a_i, b_j] = float(np.real(state.expectation_value(op)))
    return M, sites

def dump_corr_matrix_csv(M, sites, out_path: str):
    _ensure_dir(os.path.dirname(out_path) or '.')
    import pandas as _pd
    _pd.DataFrame(M, index=sites, columns=sites).to_csv(out_path)

def compute_and_dump_corr_for_L(name, pos, edges, *,
                                J1=1.0, J2=0.3, reps=2, beta=30.0, maxiter=400,
                                method='Nelder-Mead', n_restarts=6,
                                kind: str = 'SdotS', out_dir: str = 'auto'):
    out_dir = _resolve_out_dir(out_dir)
    ans = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=reps)
    H, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    res = vqd_solve_restarts(ans, H, k_levels=1, beta=beta, maxiter=maxiter,
                             method=method, n_restarts=n_restarts, verbose=False)
    gs = res['states'][0]
    if kind.lower() == 'sdots':
        M, sites = corr_matrix_SdotS(gs, pos)
        fname = f"corr_SdotS_{name}_J2_{J2:.3f}.csv"
    else:
        M, sites = corr_matrix_SzSz(gs, pos)
        fname = f"corr_SzSz_{name}_J2_{J2:.3f}.csv"
    dump_corr_matrix_csv(M, sites, os.path.join(out_dir, fname))
    return M, sites


#%% [D] High-level runners: compute & dump (no plotting)
def compute_and_dump_scan(name, pos, edges, *,
                          J1: float = 1.0,
                          J2_list = None,
                          reps: int = 2,
                          beta: float = 30.0,
                          maxiter: int = 500,
                          n_restarts: int = 8,
                          method: str = "Nelder-Mead",
                          q_points=((np.pi, np.pi), (np.pi, 0.0), (0.0, np.pi)),
                          J2_mode: str = 'diag',
                          seed_type: str = 'triad',
                          out_dir: str = 'auto',
                          with_chirality: bool = True,
                          seed: int = None):
    out_dir = _resolve_out_dir(out_dir)
    if seed is not None:
        set_run_seed(seed)
    chi_tris = find_chiral_triangles(pos, edges, J2_mode=J2_mode) if with_chirality else None
    scan, analysis = spin_scan_continuation_cached(
        name, pos, edges,
        J1=J1, J2_list=J2_list, reps=reps,
        beta=beta, maxiter=maxiter, n_restarts=n_restarts, method=method,
        q_points=q_points, J2_mode=J2_mode, seed_type=seed_type,
        chi_triples=chi_tris
    )
    tag = name.replace(' ', '_')
    dump_scan_to_csv(scan, out_dir, tag=tag)
    dump_chirality_to_csv(scan, out_dir, tag=tag)
    meta = {
        'name': name, 'J1': J1, 'reps': reps, 'J2_list': list(map(float, scan['J2'])),
        'q_points': [[float(q[0]), float(q[1])] for q in q_points],
        'J2_mode': J2_mode, 'seed_type': seed_type,
        'pos': {int(k): list(map(float,v)) for k,v in pos.items()},
        'edges': [list(map(int,e)) for e in edges],
        'chi_triples': [list(map(int,t)) for t in chi_tris] if chi_tris is not None else None,
        'seed': seed
    }
    dump_meta_json(meta, out_dir, tag=tag)
    return scan, analysis

def compute_and_dump_convergence(name, pos, edges, *,
                                 J1=1.0, J2=0.3, reps=2,
                                 beta=30.0, maxiter=400, method='Nelder-Mead', n_restarts=6,
                                 out_dir: str = 'auto'):
    out_dir = _resolve_out_dir(out_dir)
    ans = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=reps)
    H, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    res = vqd_solve_restarts(ans, H, k_levels=3, beta=beta, maxiter=maxiter,
                             method=method, n_restarts=n_restarts, verbose=False)
    tag = f"{name}_J2_{J2:.3f}".replace(' ', '_')
    dump_vqd_convergence_csv(res, out_dir, tag)
    return res
#%% [E1] (계산+저장) L=1 스캔 & 수렴 한 번만 실행
scan1, analysis1 = compute_and_dump_scan(
    "L=1", pos1, E1,
    J1=1.0, J2_list=np.linspace(0.0,0.6,13),
    reps=2, beta=30.0, maxiter=400, n_restarts=6,
    method="Nelder-Mead", J2_mode='diag', seed_type='triad',
    out_dir="./exports", with_chirality=True
)
res_conv_L1 = compute_and_dump_convergence(
    "L=1", pos1, E1,
    J1=1.0, J2=0.30, reps=2,
    beta=30.0, maxiter=400, method="Nelder-Mead", n_restarts=6,
    out_dir="./exports"
)

#%% [E2] (플롯 전용) L=1 — Energies/S(q) vs J2 (CSV에서 읽어)
plot_scan_from_csv("./exports/scan_L=1.csv", title_prefix="L=1")

#%% [E3] (플롯 전용) L=1 — VQD 수렴 그래프 (레벨별 CSV에서 읽어)
import pandas as pd
for m in (0,1,2):
    df = pd.read_csv(f"./exports/conv_L=1_J2_0.300_level{m}.csv")
    plt.figure(figsize=(5,3)); plt.plot(df["iter"], df["E"], label=f"E (level {m})")
    plt.xlabel("iter"); plt.ylabel("Energy"); plt.legend(); plt.tight_layout(); plt.show()
    plt.figure(figsize=(5,3)); plt.plot(df["iter"], df["cost"], label=f"Cost (level {m})")
    plt.xlabel("iter"); plt.ylabel("Cost"); plt.legend(); plt.tight_layout(); plt.show()

#%% [E4] (플롯 전용) L=1 — Chirality (CSV에서 읽어)
plot_chirality_from_csv("./exports/chi_L=1.csv", which='mean', title="L=1 ⟨|χ|⟩")
# 삼각형별 보고 싶으면:
# plot_chirality_from_csv("./exports/chi_L=1.csv", which='tri', max_tris=6, title="L=1 χ (triangles)")

#%% [E5] (계산+저장) L=1 — Spin correlation heatmap CSV 만들기 (한 번만)
compute_and_dump_corr_for_L("L=1", pos1, E1, J2=0.30, kind='SdotS', out_dir="./exports")
# compute_and_dump_corr_for_L("L=1", pos1, E1, J2=0.30, kind='SzSz', out_dir="./exports")

#%% [E6] (플롯 전용) L=1 — Heatmap (CSV에서 읽어)
plot_heatmap_from_csv("./exports/corr_SdotS_L=1_J2_0.300.csv", title="L=1  ⟨S·S⟩", cmap='bwr')
# plot_heatmap_from_csv("./exports/corr_SzSz_L=1_J2_0.300.csv", title="L=1  ⟨S^z S^z⟩", cmap='bwr') 