import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import RealAmplitudes
from qiskit.primitives import Estimator, Sampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQD
from qiskit_algorithms.optimizers import SLSQP
from qiskit_algorithms.state_fidelities import ComputeUncompute


# --- 1) Lieb Bloch Hamiltonian (3x3) : NN(t) + NNN(diagonal B–C: t_bc') + optional same-sublattice NNN ---
def lieb_bloch_H3_nnn(
    kx, ky, t=1.0, tprime_bc=0.2, tprime_B=0.0, tprime_C=0.0, epsA=0.0
):
    """
    t        : NN hopping A-B (x), A-C (y)
    tprime_bc: 2nd-NN diagonal B–C hopping across plaquette (Fig.1(i) reproduction: 0.2 * t)
    tprime_B : same-sublattice NNN on B-chain along x (optional; default 0)
    tprime_C : same-sublattice NNN on C-chain along y (optional; default 0)
    epsA     : onsite for A (usually 0)
    gauge:
      A at (0,0), B at (a/2,0), C at (0,a/2)
      NN:  cx = 2 t cos(kx/2),  cy = 2 t cos(ky/2)
      NNN(diagonal B–C): gamma = 4 t' cos(kx/2) cos(ky/2)
      NNN(same-sublattice): epsB = 2 tprime_B cos(kx), epsC = 2 tprime_C cos(ky)
    """
    cx = 2.0 * t * np.cos(kx / 2.0)
    cy = 2.0 * t * np.cos(ky / 2.0)
    gamma = 4.0 * tprime_bc * np.cos(kx / 2.0) * np.cos(ky / 2.0)
    epsB = 2.0 * tprime_B * np.cos(kx)
    epsC = 2.0 * tprime_C * np.cos(ky)
    return np.array(
        [[epsA, cx, cy], [cx, epsB, gamma], [cy, gamma, epsC]], dtype=complex
    )


# --- 2) Pad 3x3 -> 4x4 (embed into 2 qubits) ---
def pad_to_4x4(H3):
    H4 = np.zeros((4, 4), dtype=complex)
    H4[:3, :3] = H3
    return H4


# --- 3) 4x4 matrix -> 2-qubit Pauli operator ---
def mat_to_pauliop(H4, tol=1e-12):
    single = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.array([[1, 0], [0, -1]]),
    }
    labels = [
        "II",
        "IX",
        "IY",
        "IZ",
        "XI",
        "XX",
        "XY",
        "XZ",
        "YI",
        "YX",
        "YY",
        "YZ",
        "ZI",
        "ZX",
        "ZY",
        "ZZ",
    ]

    def P(lab):
        return np.kron(single[lab[0]], single[lab[1]])

    terms, coeffs = [], []
    for lab in labels:
        c = np.trace(P(lab).conj().T @ H4) / 4.0
        c = np.real_if_close(c).item()
        if abs(c) > tol:
            terms.append(lab)
            coeffs.append(c)
    if not terms:
        return SparsePauliOp.from_list([("II", 0.0)], num_qubits=2)
    return SparsePauliOp.from_list(list(zip(terms, coeffs)))


# --- 4) 결과에서 k개 상태의 최적 파라미터 모두 추출 ---
def _dict_to_vec(d, ansatz):
    return np.array([d[p] for p in ansatz.parameters], dtype=float)


def extract_all_param_vectors(res, k, ansatz):
    out = [None] * k
    if hasattr(res, "optimal_points") and res.optimal_points is not None:
        pts = res.optimal_points
        if isinstance(pts, (list, tuple)):
            for i in range(min(k, len(pts))):
                if isinstance(pts[i], (list, tuple, np.ndarray)):
                    vec = np.asarray(pts[i], dtype=float)
                    if vec.shape[0] == ansatz.num_parameters:
                        out[i] = vec
    if hasattr(res, "optimal_parameters") and res.optimal_parameters is not None:
        pars = res.optimal_parameters
        if isinstance(pars, (list, tuple)):
            for i in range(min(k, len(pars))):
                if out[i] is None and isinstance(pars[i], dict):
                    vec = _dict_to_vec(pars[i], ansatz)
                    if vec.shape[0] == ansatz.num_parameters:
                        out[i] = vec
    if len(out) == 1 and out[0] is None:
        if hasattr(res, "optimal_parameters") and isinstance(
            res.optimal_parameters, dict
        ):
            vec = _dict_to_vec(res.optimal_parameters, ansatz)
            if vec.shape[0] == ansatz.num_parameters:
                out[0] = vec
        if hasattr(res, "optimal_point") and isinstance(
            res.optimal_point, (list, tuple, np.ndarray)
        ):
            vec = np.asarray(res.optimal_point, dtype=float)
            if vec.shape[0] == ansatz.num_parameters:
                out[0] = vec
    return out


# --- 5) k-경로 (Γ–M–X–Γ) ---
def interpolate(p0, p1, n):
    t = np.linspace(0, 1, n, endpoint=False)
    return np.c_[p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]


G, M, X = (0.0, 0.0), (np.pi, np.pi), (np.pi, 0.0)
nseg = 40
kpath = np.vstack(
    [interpolate(G, M, nseg), interpolate(M, X, nseg), interpolate(X, G, nseg + 1)]
)
ticks = [0, nseg, 2 * nseg, 3 * nseg]
tick_labels = [r"$\Gamma$", "M", "X", r"$\Gamma$"]

# --- 6) 백엔드/앤자츠/하이퍼파라미터 ---
estimator = Estimator()
sampler = Sampler()
fidelity = ComputeUncompute(sampler)

ansatz = RealAmplitudes(2, reps=2, entanglement="full")  # num_parameters = 6
optimizer = SLSQP(maxiter=300, ftol=1e-9, eps=1e-8)

num_states = 3
beta_penalty = 10.0
degeneracy_epsilon = 10.0

vqd = VQD(
    estimator=estimator,
    fidelity=fidelity,
    ansatz=ansatz,
    optimizer=optimizer,
    k=num_states,
    betas=[beta_penalty] * (num_states - 1),
)


def make_initial_matrix(prev_inits, ansatz, jitter=0.0):
    k = len(prev_inits)
    p = ansatz.num_parameters
    valid = [v for v in prev_inits if v is not None and len(v) == p]
    if len(valid) == 0:
        return None
    base = np.asarray(valid[0], dtype=float)
    M = np.zeros((k, p), dtype=float)
    rng = np.random.default_rng()
    for i in range(k):
        if prev_inits[i] is not None and len(prev_inits[i]) == p:
            vec = np.asarray(prev_inits[i], dtype=float)
        else:
            vec = base.copy()
            if jitter > 0.0:
                vec += jitter * (rng.random(p) - 0.5)
        M[i] = vec
    return M


# --- 7) VQD along k-path (with NNN) ---
energies = []
prev_inits = [None] * num_states

t = 1.0
tp = 0.5  # <- Figure (i): second-nearest diagonal B–C hopping strength

for step, (kx, ky) in enumerate(kpath):
    print(f"[{step + 1:03d}/{len(kpath)}] kx={kx:.4f}, ky={ky:.4f}")

    H3 = lieb_bloch_H3_nnn(kx, ky, t=t, tprime_bc=tp, tprime_B=0.0, tprime_C=0.0)
    Hq = mat_to_pauliop(pad_to_4x4(H3))

    # padding으로 생긴 여분 상태 벌점
    penalty = SparsePauliOp.from_list(
        [
            ("II", +0.25 * degeneracy_epsilon),
            ("IZ", -0.25 * degeneracy_epsilon),
            ("ZI", -0.25 * degeneracy_epsilon),
            ("ZZ", +0.25 * degeneracy_epsilon),
        ]
    )
    Hq = Hq + penalty

    vqd.initial_point = make_initial_matrix(prev_inits, ansatz, jitter=0.0)
    res = vqd.compute_eigenvalues(Hq)

    e_vals = [float(np.real(x)) for x in res.eigenvalues]
    print("  eigenvalues:", e_vals)
    energies.append(e_vals)

    new_inits = extract_all_param_vectors(res, num_states, ansatz)
    for i in range(num_states):
        if new_inits[i] is not None and len(new_inits[i]) == ansatz.num_parameters:
            prev_inits[i] = new_inits[i]

bands = np.array(energies).T  # (3, Nk)

# --- 8) CSV 저장 ---
np.savetxt(
    "lieb_bloch_bands_tprime.csv",
    bands.real.T,
    delimiter=",",
    header="band1,band2,band3",
    comments="",
)

# --- 9) Plot ---
plt.figure(figsize=(6, 4), dpi=140)
for i, b in enumerate(bands):
    plt.plot(b, linewidth=1.8, label=f"{i}-th excited")
for tpos in ticks:
    plt.axvline(tpos, color="k", linewidth=0.8)
plt.legend()
plt.xticks(ticks, tick_labels)
plt.ylabel("energy / t")
plt.xlim(0, bands.shape[1] - 1)
plt.tight_layout()
plt.show()
