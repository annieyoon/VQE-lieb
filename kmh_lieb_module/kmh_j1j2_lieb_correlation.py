from kmh_j1j2_lieb import *
from kmh_j1j2_lieb import _prep_SdotS_prepared
from kmh_j1j2_lieb import _pauli_label_twoq

import matplotlib.pyplot as plt
import numpy as np

def measure_edge_correlations(state, pos, edges):
    """
    주어진 상태(state)에서 각 edge (i,j)에 대해
    <S_i · S_j> correlation 값을 계산한다.
    반환: dict[(i,j)] = expectation value
    """
    out = {}
    for (i, j) in edges:
        prepared = _prep_SdotS_prepared(pos, i, j)
        out[(i, j)] = expval_from_prepared(state, prepared)
    return out

def measure_all_correlations(state, pos, edges):
    """
    주어진 상태에서 NN, NNN correlation을 각각 계산
    반환:
      results = { "NN": {...}, "NNN": {...} }
    """
    results = {}
    # NN correlations
    results["NN"] = measure_SdotS_pairs(state, pos, edges)

    # NNN correlations
    NNN, _ = find_NNN_pairs(edges)
    results["NNN"] = measure_SdotS_pairs(state, pos, NNN)

    return results


def measure_S_components(state, pos, pairs):
    """
    각 (i,j) 쌍에 대해 <S_i^x S_j^x>, <S_i^y S_j^y>, <S_i^z S_j^z> 계산
    반환: dict[(i,j)] = (Sx, Sy, Sz)
    """
    sites = sorted(pos.keys())
    n = len(sites)
    site_index = {s: k for k,s in enumerate(sites)}
    results = {}

    for (i,j) in pairs:
        if i == j:
            results[(i,j)] = (0.25,0.25,0.25)  # self-term = <S^2>=3/4, 균등분배
            continue

        a, b = site_index[i], site_index[j]
        vals = []
        for ax in 'XYZ':
            lbl = _pauli_label_twoq(n, a, b, ax)
            prepared = prep_expval(SparsePauliOp.from_list([(lbl,0.25)]))
            val = expval_from_prepared(state, prepared)
            vals.append(val)
        results[(i,j)] = tuple(vals)
    return results


def plot_nn_nnn_correlations(corrs, title="Spin Correlations"):
    """
    corrs: { "NN": {(i,j): val}, "NNN": {(i,j): val} }
    """
    fig, axes = plt.subplots(1, 2, figsize=(12,4), sharey=True)

    # NN
    nn_edges = [f"{i}-{j}" for (i,j) in corrs["NN"].keys()]
    nn_vals = list(corrs["NN"].values())
    axes[0].bar(np.arange(len(nn_edges)), nn_vals, color="tab:blue")
    axes[0].set_xticks(np.arange(len(nn_edges)))
    axes[0].set_xticklabels(nn_edges, rotation=45)
    axes[0].set_title("NN Correlations")
    axes[0].set_ylabel("<S·S>")

    # NNN
    nnn_edges = [f"{i}-{j}" for (i,j) in corrs["NNN"].keys()]
    nnn_vals = list(corrs["NNN"].values())
    axes[1].bar(np.arange(len(nnn_edges)), nnn_vals, color="tab:orange")
    axes[1].set_xticks(np.arange(len(nnn_edges)))
    axes[1].set_xticklabels(nnn_edges, rotation=45)
    axes[1].set_title("NNN Correlations")

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()

def build_correlation_matrix(state, pos):
    """
    모든 site 쌍 (i,j)에 대한 <S_i · S_j> correlation 행렬 계산
    반환: (matrix, labels)
      - matrix[i,j] = <S_i · S_j>
      - labels = site indices
    """
    sites = sorted(pos.keys())
    n = len(sites)
    mat = np.zeros((n,n))

    for a in range(n):
        for b in range(n):
            prepared = _prep_SdotS_prepared(pos, sites[a], sites[b])
            mat[a,b] = expval_from_prepared(state, prepared)

    return mat, sites


def plot_correlation_heatmap(matrix, labels, edges, title="Correlation Heatmap",
                             savepath=None, mark_edges=True):
    """
    matrix: correlation matrix
    labels: site labels
    edges: NN edge list
    mark_edges=True → NN / NNN 위치에 심볼 표기
    """
    fig, ax = plt.subplots(figsize=(6,5))
    cax = ax.matshow(matrix, cmap="RdBu_r", vmin=-0.75, vmax=0.25)
    fig.colorbar(cax)

    n = len(labels)
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, rotation=90)
    ax.set_yticklabels(labels)
    ax.set_title(title, pad=15)

    if mark_edges:
        # NN: 채워진 원
        nn_pairs = set(tuple(sorted(e)) for e in edges)
        # NNN: 빈 원
        nnn_pairs, _ = find_NNN_pairs(edges)
        nnn_pairs = set(tuple(sorted(e)) for e in nnn_pairs)

        site_index = {s: k for k,s in enumerate(labels)}

        for (i,j) in nn_pairs:
            x, y = site_index[i], site_index[j]
            ax.scatter(x, y, marker="o", s=80, facecolor="none", edgecolor="black", linewidth=1.5)
            ax.scatter(y, x, marker="o", s=80, facecolor="none", edgecolor="black", linewidth=1.5)

        for (i,j) in nnn_pairs:
            x, y = site_index[i], site_index[j]
            ax.scatter(x, y, marker="o", s=50, facecolor="black", edgecolor="white", linewidth=1)
            ax.scatter(y, x, marker="o", s=50, facecolor="black", edgecolor="white", linewidth=1)

    plt.tight_layout()
    if savepath:
        plt.savefig(savepath, dpi=150)
        plt.close(fig)
    else:
        plt.show()





#%============ Demo: Spin Correlations ============%

spin_defaults=(dict(beta=30.0, maxiter=500, method="COBYLA", n_restarts=1),
                            dict(beta=30.0, maxiter=500, method="COBYLA"))
#########NNN and NN 막대그래프###########

'''
# Ground state 얻기
ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=1.0, J2=0.3, reps=2)
H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=1.0, J2=0.3)
print("start VQD...")
res = vqd_auto(ans_spin, H_spin, k_levels=1, spin_defaults=spin_defaults, use_restarts=True, verbose=False)

gs = res["states"][0]

# (1) NN + NNN correlation 계산
corrs = measure_all_correlations(gs, pos1, E1)
print("NN correlations:", corrs["NN"])
print("NNN correlations:", corrs["NNN"])

# (2) 성분별로 분해 후 그래프
plot_nn_nnn_correlations(corrs, title="NN vs NNN Spin Correlations")
'''
######### heatmap ##########
# Ground state 얻기
'''
ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=1.0, J2=0.3, reps=2)
H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=1.0, J2=0.3)
res = vqd_auto(ans_spin, H_spin, k_levels=1, spin_defaults=spin_defaults, use_restarts=True, verbose=False)

gs = res["states"][0]

# correlation matrix 생성
mat, labels = build_correlation_matrix(gs, pos1)

# heatmap 출력
plot_correlation_heatmap(mat, labels, title="Full <S·S> Correlation Heatmap")
'''