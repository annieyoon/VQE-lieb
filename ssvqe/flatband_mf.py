#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Mean-field (MF) Hubbard model on the Lieb lattice (Gouveia & Dias, 2015).
Implements the 6×6 MF Bloch Hamiltonian with spiral order (q_x, q_y) and
magnetization amplitude m, including the diagonal MF constant term.

Provides both classical (NumPy) diagonalization and a VQD (Qiskit) path
that pads 6×6 → 8×8 (3 qubits), converts to Pauli, and adds a projector
penalty to keep the padded subspace high in energy. Also prints k-point
progress of the form "[MF] i/N" or "[VQD] i/N".

Subcommands
-----------
- bands:      MF bands via NumPy eigensolver along Γ–M–X–Γ
- vqd-bands:  Same bands but using VQD (quantum) per k-point
- optimize:   (coarse) grid search over (qx, qy, m) to minimize MF energy

Examples
--------
python lieb_hubbard_mean_field.py bands --U 4 --n 1.0 --qx 3.14159 --qy 3.14159 --m 0.6 --progress
python lieb_hubbard_mean_field.py vqd-bands --U 4 --n 1.0 --qx 3.14159 --qy 3.14159 --m 0.6 --reps 2 --maxiter 200 --progress
"""

import argparse
from dataclasses import dataclass
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from qiskit.circuit.library import RealAmplitudes
from qiskit.primitives import Estimator, Sampler

# --- Qiskit / VQD imports (optional path) ---
from qiskit.quantum_info import SparsePauliOp
from qiskit_algorithms import VQD
from qiskit_algorithms.optimizers import SLSQP
from qiskit_algorithms.state_fidelities import ComputeUncompute


# ------------------------------
# 1) Utility: Γ–M–X–Γ path
# ------------------------------
def _interp(p0, p1, n: int):
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    return np.c_[p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]


def k_path_GMXG(nseg: int = 60) -> Tuple[np.ndarray, List[int], List[str]]:
    G, M, X = (0.0, 0.0), (np.pi, np.pi), (np.pi, 0.0)
    kpath = np.vstack(
        [
            _interp(G, M, nseg),
            _interp(M, X, nseg),
            _interp(X, G, nseg + 1),
        ]
    )
    ticks = [0, nseg, 2 * nseg, 3 * nseg]
    labels = ["Γ", "M", "X", "Γ"]
    return kpath, ticks, labels


# --------------------------------------------------------
# 2) Non-interacting sublattice fillings n_A, n_B, n_C(n)
# --------------------------------------------------------
@dataclass
class SublatticeFillings:
    nA: float
    nB: float
    nC: float


def lieb_sublattice_fillings(n: float) -> SublatticeFillings:
    """Map global filling n∈[0,2] to (nA,nB,nC) as in TB limit (paper Fig.2b).
    Each nX is per-site occupancy in [0,2].
    """
    if n < 0 or n > 2:
        raise ValueError("n must be in [0, 2]")
    if n <= 2.0 / 3.0:
        nA = 1.5 * n
        nB = nC = 0.75 * n
    elif n <= 4.0 / 3.0:
        nA = 1.0
        nB = nC = 0.5 + 1.5 * (n - 2.0 / 3.0)
    else:
        nA = 1.0 + 1.5 * (n - 4.0 / 3.0)
        nB = nC = 1.5 + 0.75 * (n - 4.0 / 3.0)
    return SublatticeFillings(nA, nB, nC)


# -------------------------------------------------
# 3) MF Hamiltonian H_MF(k) for Lieb lattice (6x6)
# -------------------------------------------------
@dataclass
class MFParams:
    U: float = 0.0
    t: float = 1.0
    qx: float = 0.0
    qy: float = 0.0
    m: float = 0.0
    n: float = 1.0  # global filling in [0, 2]


def H_mf_lieb(
    kx: float, ky: float, params: MFParams, nA: float, nB: float, nC: float
) -> np.ndarray:
    """6×6 MF Bloch H as in paper Eq.(6). Basis: (A↑, B↑, C↑, A↓, B↓, C↓)."""
    U, t, qx, qy, m = params.U, params.t, params.qx, params.qy, params.m

    eikx = np.exp(1j * kx)
    eiky = np.exp(1j * ky)
    ei_kx_2q = np.exp(1j * (kx + 2 * qx))
    ei_ky_2q = np.exp(1j * (ky + 2 * qy))
    ei_qx = np.exp(1j * qx)
    ei_qy = np.exp(1j * qy)

    H = np.zeros((6, 6), dtype=complex)

    # Diagonals (Hartree): U n_X / 2 on each spin block
    H[0, 0] = U * nA / 2.0
    H[1, 1] = U * nB / 2.0
    H[2, 2] = U * nC / 2.0
    H[3, 3] = U * nA / 2.0
    H[4, 4] = U * nB / 2.0
    H[5, 5] = U * nC / 2.0

    # Spin-up hopping (top-left 3×3)
    H[0, 1] = -t * (1.0 + eiky)
    H[1, 0] = -t * (1.0 + np.conj(eiky))
    H[0, 2] = -t * (1.0 + eikx)
    H[2, 0] = -t * (1.0 + np.conj(eikx))

    # Spin-down hopping (bottom-right 3×3)
    H[3, 4] = -t * (1.0 + ei_ky_2q)
    H[4, 3] = -t * (1.0 + np.conj(ei_ky_2q))
    H[3, 5] = -t * (1.0 + ei_kx_2q)
    H[5, 3] = -t * (1.0 + np.conj(ei_kx_2q))

    # Spin-flip terms (between ↑ and ↓ blocks)
    H[0, 3] = -0.5 * m * U
    H[3, 0] = -0.5 * m * U
    H[1, 4] = -0.5 * m * U * np.conj(ei_qy)
    H[4, 1] = -0.5 * m * U * ei_qy
    H[2, 5] = -0.5 * m * U * np.conj(ei_qx)
    H[5, 2] = -0.5 * m * U * ei_qx

    return H


# ------------------------------------------
# 4) Classical: bands along Γ–M–X–Γ
# ------------------------------------------


def bands_along_path(
    params: MFParams,
    nseg: int = 60,
    progress: bool = False,
) -> Tuple[np.ndarray, List[int], List[str]]:
    fills = lieb_sublattice_fillings(params.n)
    nA, nB, nC = fills.nA, fills.nB, fills.nC

    kpath, ticks, labels = k_path_GMXG(nseg)
    bands = []
    kcount = kpath.shape[0]
    for idx, (kx, ky) in enumerate(kpath, start=1):
        if progress:
            print(f"[MF] {idx}/{kcount}  k=({kx:.3f},{ky:.3f})")
        Hk = H_mf_lieb(kx, ky, params, nA, nB, nC)
        w = np.linalg.eigvalsh(Hk)
        bands.append(w.real)
    return np.array(bands).T, ticks, labels


# ------------------------------------------------------------
# 5) Helpers: pad, Pauli mapping, and projector penalty (VQD)
# ------------------------------------------------------------


def pad_to_8x8(H6: np.ndarray) -> np.ndarray:
    H8 = np.zeros((8, 8), dtype=complex)
    H8[:6, :6] = H6
    return H8


def mat_to_pauliop_nqubits(M: np.ndarray, nqubits: int) -> SparsePauliOp:
    """Expand an arbitrary 2^n × 2^n matrix onto the n-qubit Pauli basis."""
    dim = 2**nqubits
    if M.shape != (dim, dim):
        raise ValueError("Matrix dimension mismatch for given nqubits")

    # Single-qubit Paulis
    I = np.array([[1, 0], [0, 1]], dtype=complex)
    X = np.array([[0, 1], [1, 0]], dtype=complex)
    Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    single = {"I": I, "X": X, "Y": Y, "Z": Z}

    # Generate all tensor products
    labels = []
    mats = []

    def kron_chain(seq):
        out = single[seq[0]]
        for s in seq[1:]:
            out = np.kron(out, single[s])
        return out

    def gen_labels(k):
        if k == 0:
            return [""]
        prev = gen_labels(k - 1)
        out = []
        for p in prev:
            for s in ("I", "X", "Y", "Z"):
                out.append(p + s)
        return out

    labels = gen_labels(nqubits)
    for lab in labels:
        mats.append(kron_chain(list(lab)))

    # Coefficients c_P = Tr(P^† M) / 2^n
    coeffs = []
    kept_labels = []
    for lab, P in zip(labels, mats):
        c = np.trace(P.conj().T @ M) / dim
        c = np.real_if_close(c)
        if abs(c) > 1e-12:
            coeffs.append(c.item())
            kept_labels.append(lab)

    if not kept_labels:
        return SparsePauliOp.from_list([("I" * nqubits, 0.0)], num_qubits=nqubits)
    return SparsePauliOp.from_list(list(zip(kept_labels, coeffs)), num_qubits=nqubits)


def projector_penalty_pauli(
    bad_states: List[int], nqubits: int, eps: float = 10.0
) -> SparsePauliOp:
    """Return SparsePauliOp for eps * sum_{i in bad_states} |i><i| in computational basis."""
    dim = 2**nqubits
    D = np.zeros((dim, dim), dtype=complex)
    for i in bad_states:
        if 0 <= i < dim:
            D[i, i] += eps
    return mat_to_pauliop_nqubits(D, nqubits)


# ------------------------------------------
# 6) VQD bands along Γ–M–X–Γ (3 qubits)
# ------------------------------------------


def vqd_bands_along_path(
    params: MFParams,
    nseg: int = 40,
    reps: int = 2,
    maxiter: int = 200,
    progress: bool = False,
) -> Tuple[np.ndarray, List[int], List[str]]:
    """Compute lowest 6 eigenvalues of 6×6 H(k) using VQD on 3 qubits.
    We pad to 8×8, convert to Pauli, and add a penalty to lift padded |6>,|7|.
    """
    fills = lieb_sublattice_fillings(params.n)
    nA, nB, nC = fills.nA, fills.nB, fills.nC

    kpath, ticks, labels = k_path_GMXG(nseg)

    estimator = Estimator()
    sampler = Sampler()
    fidelity = ComputeUncompute(sampler)
    ansatz = RealAmplitudes(3, reps=reps, entanglement="full")
    optimizer = SLSQP(maxiter=maxiter)
    vqd = VQD(
        estimator=estimator,
        fidelity=fidelity,
        ansatz=ansatz,
        optimizer=optimizer,
        k=6,
        betas=[5.0] * 5,
    )

    penalty = projector_penalty_pauli([6, 7], nqubits=3, eps=10.0)

    bands = []
    init = None
    kcount = kpath.shape[0]
    for idx, (kx, ky) in enumerate(kpath, start=1):
        if progress:
            print(f"[VQD] {idx}/{kcount}  k=({kx:.3f},{ky:.3f})")
        H6 = H_mf_lieb(kx, ky, params, nA, nB, nC)
        H8 = pad_to_8x8(H6)
        Hq = mat_to_pauliop_nqubits(H8, 3) + penalty
        if init is not None:
            vqd.initial_point = init  # warm start
        res = vqd.compute_eigenvalues(operator=Hq)
        vals = np.array(res.eigenvalues).real.tolist()
        bands.append(vals[:6])
        init = vqd.initial_point
        if progress:
            head = ", ".join(f"{e:.3f}" for e in vals[:3])
            print(f"       lowest3 = [{head}]")

    return np.array(bands).T, ticks, labels


# --------------------------------------------------------
# 7) Total MF energy (per cell) and coarse optimization
# --------------------------------------------------------


def mf_total_energy_per_cell(params: MFParams, Nkx: int = 24, Nky: int = 24) -> float:
    fills = lieb_sublattice_fillings(params.n)
    nA, nB, nC = fills.nA, fills.nB, fills.nC
    kxs = np.linspace(0.0, 2.0 * np.pi, Nkx, endpoint=False)
    kys = np.linspace(0.0, 2.0 * np.pi, Nky, endpoint=False)

    eigs = []
    for kx in kxs:
        for ky in kys:
            w = np.linalg.eigvalsh(H_mf_lieb(kx, ky, params, nA, nB, nC)).real
            eigs.extend(w.tolist())
    eigs = np.array(eigs)
    eigs.sort()

    Nk = Nkx * Nky
    Nelec_per_cell = 3.0 * params.n
    Nocc = int(round(Nelec_per_cell * Nk))
    band_energy = eigs[:Nocc].sum() / Nk

    const_term = params.U / 4.0 * (3.0 * params.m**2 - nA**2 - nB**2 - nC**2)
    return band_energy + const_term


def coarse_optimize_qm(
    U: float,
    n: float,
    t: float = 1.0,
    Nkx: int = 16,
    Nky: int = 16,
    Nq: int = 7,
    Nm: int = 15,
    qx_range: Tuple[float, float] = (0.0, np.pi),
    qy_range: Tuple[float, float] = (0.0, np.pi),
    m_range: Tuple[float, float] = (0.0, 2.0),
) -> Tuple[MFParams, float]:
    qxs = np.linspace(qx_range[0], qx_range[1], Nq)
    qys = np.linspace(qy_range[0], qy_range[1], Nq)
    ms = np.linspace(m_range[0], m_range[1], Nm)

    bestE = np.inf
    best = None
    for qx in qxs:
        for qy in qys:
            for m in ms:
                params = MFParams(U=U, t=t, qx=qx, qy=qy, m=m, n=n)
                E = mf_total_energy_per_cell(params, Nkx=Nkx, Nky=Nky)
                if E < bestE:
                    bestE, best = E, params
    assert best is not None
    return best, bestE


# ---------------------
# 8) CLI and plotting
# ---------------------


def main():
    parser = argparse.ArgumentParser(description="MF Hubbard on Lieb lattice")
    sub = parser.add_subparsers(dest="cmd", required=True)

    # bands (NumPy)
    p_bands = sub.add_parser("bands", help="Plot MF bands along Γ–M–X–Γ (NumPy)")
    p_bands.add_argument("--U", type=float, default=0.0)
    p_bands.add_argument("--n", type=float, default=1.0)
    p_bands.add_argument("--m", type=float, default=0.0)
    p_bands.add_argument("--qx", type=float, default=0.0)
    p_bands.add_argument("--qy", type=float, default=0.0)
    p_bands.add_argument("--t", type=float, default=1.0)
    p_bands.add_argument("--nseg", type=int, default=60)
    p_bands.add_argument("--save", type=str, default="")
    p_bands.add_argument(
        "--progress", action="store_true", help="print k-point progress"
    )

    # vqd-bands (Quantum)
    p_vqd = sub.add_parser(
        "vqd-bands", help="Plot MF bands along Γ–M–X–Γ using VQD (3 qubits)"
    )
    p_vqd.add_argument("--U", type=float, required=True)
    p_vqd.add_argument("--n", type=float, required=True)
    p_vqd.add_argument("--m", type=float, required=True)
    p_vqd.add_argument("--qx", type=float, required=True)
    p_vqd.add_argument("--qy", type=float, required=True)
    p_vqd.add_argument("--t", type=float, default=1.0)
    p_vqd.add_argument("--nseg", type=int, default=40)
    p_vqd.add_argument("--reps", type=int, default=2)
    p_vqd.add_argument("--maxiter", type=int, default=200)
    p_vqd.add_argument("--save", type=str, default="")
    p_vqd.add_argument(
        "--progress", action="store_true", help="print k-point progress during VQD"
    )

    # optimize (coarse)
    p_opt = sub.add_parser(
        "optimize", help="Coarse search over (qx,qy,m) to minimize MF energy"
    )
    p_opt.add_argument("--U", type=float, required=True)
    p_opt.add_argument("--n", type=float, required=True)
    p_opt.add_argument("--t", type=float, default=1.0)
    p_opt.add_argument("--Nkx", type=int, default=16)
    p_opt.add_argument("--Nky", type=int, default=16)
    p_opt.add_argument("--Nq", type=int, default=7)
    p_opt.add_argument("--Nm", type=int, default=15)

    args = parser.parse_args()

    if args.cmd == "bands":
        params = MFParams(
            U=args.U, n=args.n, m=args.m, qx=args.qx, qy=args.qy, t=args.t
        )
        bands, ticks, labels = bands_along_path(
            params, nseg=args.nseg, progress=args.progress
        )
        plt.figure(figsize=(6.2, 4.2), dpi=140)
        for i in range(bands.shape[0]):
            plt.plot(bands[i], linewidth=1.6)
        for tpos in ticks:
            plt.axvline(tpos, color="k", linewidth=0.8)
        plt.xticks(ticks, labels)
        plt.ylabel("energy / t")
        plt.title(
            rf"MF bands (U/t={params.U / params.t:.2f}, n={params.n:.3f}, m={params.m:.3f}, q=({params.qx:.2f},{params.qy:.2f}))"
        )
        plt.tight_layout()
        if args.save:
            plt.savefig(args.save, bbox_inches="tight", dpi=200)
        plt.show()

    elif args.cmd == "vqd-bands":
        params = MFParams(
            U=args.U, n=args.n, m=args.m, qx=args.qx, qy=args.qy, t=args.t
        )
        bands, ticks, labels = vqd_bands_along_path(
            params,
            nseg=args.nseg,
            reps=args.reps,
            maxiter=args.maxiter,
            progress=args.progress,
        )
        plt.figure(figsize=(6.2, 4.2), dpi=140)
        for i in range(bands.shape[0]):
            plt.plot(bands[i], linewidth=1.6)
        for tpos in ticks:
            plt.axvline(tpos, color="k", linewidth=0.8)
        plt.xticks(ticks, labels)
        plt.ylabel("energy / t")
        plt.title(
            rf"VQD bands (U/t={params.U / params.t:.2f}, n={params.n:.3f}, m={params.m:.3f}, q=({params.qx:.2f},{params.qy:.2f}))"
        )
        plt.tight_layout()
        if args.save:
            plt.savefig(args.save, bbox_inches="tight", dpi=200)
        plt.show()

    elif args.cmd == "optimize":
        best, Ebest = coarse_optimize_qm(
            U=args.U,
            n=args.n,
            t=args.t,
            Nkx=args.Nkx,
            Nky=args.Nky,
            Nq=args.Nq,
            Nm=args.Nm,
        )
        print("Best parameters:")
        print(f"  U = {best.U}")
        print(f"  n = {best.n}")
        print(f"  t = {best.t}")
        print(f"  qx = {best.qx}")
        print(f"  qy = {best.qy}")
        print(f"  m  = {best.m}")
        print(f"Minimum energy per cell ≈ {Ebest}")


if __name__ == "__main__":
    main()
