from kmh_j1j2_lieb_correlation import *

spin_defaults=(dict(beta=30.0, maxiter=500, method="COBYLA", n_restarts=10),
                            dict(beta=30.0, maxiter=500, method="COBYLA"))


def sweep_J2_and_save(pos, edges, J1=1.0, J2_values=None, reps=2, save_dir="figures"):
    if J2_values is None:
        J2_values = np.linspace(0, 0.5, 10)

    for idx, J2 in enumerate(J2_values):
        print(f"\n=== J2 Sweep {idx+1}/{len(J2_values)}: J2={J2:.3f} ===")
        ans_spin = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=reps)
        H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
        res = vqd_auto(ans_spin, H_spin, k_levels=1, spin_defaults=spin_defaults,
                       use_restarts=True, verbose=False)

        gs = res["states"][0]
        mat, labels = build_correlation_matrix(gs, pos)

        fname = f"{save_dir}/corr_heatmap_J2_{J2:.2f}.png"
        plot_correlation_heatmap(mat, labels, E1,
                         title=f"<S·S> Heatmap (J2={J2:.2f})",
                         savepath=f"figures/corr_heatmap_J2_{J2:.2f}.png",
                         mark_edges=True)
        print(f"Saved: {fname}")

sweep_J2_and_save(pos1, E1, J1=1.0, J2_values=np.linspace(0,0.5,10),
                  reps=2, save_dir="figures")
