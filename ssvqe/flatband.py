import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import RealAmplitudes
from qiskit.primitives import Estimator, Sampler
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQD
from qiskit_algorithms.optimizers import SLSQP
from qiskit_algorithms.state_fidelities import ComputeUncompute


# --- 1) Lieb Bloch Hamiltonian (3x3, nearest-neighbor t) ---
def lieb_bloch_H3(kx, ky, t=1.0):
    cx = 2.0 * t * np.cos(kx / 2.0)
    cy = 2.0 * t * np.cos(ky / 2.0)
    return np.array([[0.0, cx, cy], [cx, 0.0, 0.0], [cy, 0.0, 0.0]], dtype=complex)


# --- 2) Pad 3x3 -> 4x4 (embed into 2 qubits) ---
def pad_to_4x4(H3):
    H4 = np.zeros((4, 4), dtype=complex)
    H4[:3, :3] = H3
    return H4


# --- 3) 4x4 matrix -> 2-qubit Pauli operator ---
def mat_to_pauliop(H4, tol=1e-12):
    import numpy as np
    from qiskit.quantum_info import SparsePauliOp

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

    # 모든 계수가 0이면(=0 해밀토니언) 큐빗 수를 명시해서 반환
    if not terms:
        return SparsePauliOp.from_list([("II", 0.0)], num_qubits=2)

    return SparsePauliOp.from_list(list(zip(terms, coeffs)))


# --- 4) Build VQD (k = 3 eigenvalues) ---
estimator = Estimator()
sampler = Sampler()
fidelity = ComputeUncompute(sampler)  # required by VQD
ansatz = RealAmplitudes(2, reps=2, entanglement="full")
optimizer = SLSQP(maxiter=300)
vqd = VQD(
    estimator=estimator,
    fidelity=fidelity,
    ansatz=ansatz,
    optimizer=optimizer,
    k=3,  # <-- 반환할 고유값 개수 (중간 flat 포함 총 3개)
    betas=[5.0, 5.0],
)  # 길이 k-1


# --- 5) High-symmetry path Γ–M–X–Γ ---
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

# --- 6) Solve with VQD along k-path ---
energies = []
init_point = None
for kx, ky in kpath:
    print(f"Computing kx={kx:.2f}, ky={ky:.2f}...")
    H3 = lieb_bloch_H3(kx, ky, t=1.0)
    Hq = mat_to_pauliop(pad_to_4x4(H3))

    # 0 band degeneracy 없애기 (4*4 padding 무시)
    epsilon = 10.0  # t 단위로 충분히 크게
    penalty = SparsePauliOp.from_list(
        [
            ("II", +0.25 * epsilon),
            ("IZ", -0.25 * epsilon),
            ("ZI", -0.25 * epsilon),
            ("ZZ", +0.25 * epsilon),
        ]
    )
    Hq = Hq + penalty

    if init_point is not None:
        vqd.initial_point = init_point  # warm start

    res = vqd.compute_eigenvalues(Hq)
    print(f"  Eigenvalues: {res.eigenvalues}")
    # res.eigenvalues: lowest k energies
    energies.append(list(res.eigenvalues))
    init_point = (
        vqd.initial_point
    )  # keep previous (or use res.optimal_parameters if exposed)

bands = np.array(energies).T  # shape (3, Nk)

# Save bands data to a CSV file
np.savetxt(
    "lieb_bloch_bands.csv",
    bands.real.T,
    delimiter=",",
    header="band1,band2,band3",
    comments="",
)

# --- 7) Plot (energy/t) ---
plt.figure(figsize=(6, 4), dpi=140)
for i, b in enumerate(bands):
    plt.plot(b, linewidth=1.8, label=f"{i}-th excited")
plt.legend()
for tpos in ticks:
    plt.axvline(tpos, color="k", linewidth=0.8)
plt.xticks(ticks, tick_labels)
plt.ylabel("energy / t")
plt.xlim(0, bands.shape[1] - 1)
plt.tight_layout()
plt.show()
