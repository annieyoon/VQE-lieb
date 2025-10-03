from kmh_j1j2_lieb_correlation import *

spin_defaults=(dict(beta=30.0, maxiter=500, method="COBYLA", n_restarts=6),
                            dict(beta=30.0, maxiter=500, method="COBYLA"))


def sweep_J2_and_save(pos, edges, J1=1.0, J2_values=None, reps=2, save_dir="figures", 
                      k_levels=1, run_convergence_analysis=True):
    if J2_values is None:
        J2_values = np.linspace(0, 0.4, 5)

    for idx, J2 in enumerate(J2_values):
        print(f"\n=== J2 Sweep {idx+1}/{len(J2_values)}: J2={J2:.3f} ===")
        ans_spin = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=reps)
        H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
        res = vqd_auto(ans_spin, H_spin, k_levels=k_levels, spin_defaults=spin_defaults,
                       use_restarts=True, verbose=False, use_multithreading=False)

        gs = res["states"][0]
        mat, labels = build_correlation_matrix(gs, pos)

        fname = f"{save_dir}/corr_heatmap_J2_{J2:.2f}.png"
        plot_correlation_heatmap(mat, labels, E1,
                         title=f"<S·S> Heatmap (J2={J2:.2f})",
                         savepath=f"figures/corr_heatmap_J2_{J2:.2f}.png",
                         mark_edges=True)
        print(f"Saved: {fname}")
        
        # Run convergence and depth analysis for each J2
        if run_convergence_analysis:
            plot_vqd_iteration_convergence(res, title=f"J1-J2 (J2={J2:.3f}): iteration convergence")

sweep_J2_and_save(pos1, E1, J1=1.0, J2_values=np.linspace(0,0.5,10),
                  reps=3, save_dir="figures", k_levels=1, run_convergence_analysis=True)
