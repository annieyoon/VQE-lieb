from kmh_j1j2_lieb_correlation import *
import os

def vqd_solve_with_snapshots(ansatz, H, k_levels=1, beta=30.0, maxiter=500, 
                           method="COBYLA", n_restarts=6, snapshot_interval=50,
                           save_dir="snapshots", verbose=True):
    """
    Modified VQD that saves parameter snapshots every snapshot_interval steps
    for correlation heatmap generation.
    """
    prepared = prep_expval(H)
    params_per = ansatz.num_parameters()
    prev_states = []
    results = {"energies": [], "states": [], "params": [], "hist": []}
    
    def one_opt_with_snapshots(x0, beta_current, level_idx):
        hist = {"cost": [], "E": [], "overlaps": [], "snapshots": []}
        pbar = tqdm(total=maxiter, desc=f"opt steps (level {level_idx})", leave=True)
        step_count = 0
        
        def cost_fn(theta):
            nonlocal step_count
            sv = state_from_ansatz(ansatz, np.asarray(theta, float))
            E  = expval_from_prepared(sv, prepared)
            ovs = overlaps_squared(sv, prev_states)
            val = E + beta_current * sum(ovs)
            
            hist["cost"].append(val)
            hist["E"].append(E)
            hist["overlaps"].append(ovs)
            
            # Save snapshot every snapshot_interval steps
            if step_count % snapshot_interval == 0:
                snapshot = {
                    'step': step_count,
                    'theta': np.copy(theta),
                    'state': sv.copy(),
                    'energy': E,
                    'cost': val
                }
                hist["snapshots"].append(snapshot)
                if verbose:
                    print(f"  Snapshot saved at step {step_count}, E={E:.6f}")
            
            step_count += 1
            pbar.update(1)
            return val

        opt = minimize(cost_fn, x0, method=method, options={"maxiter": maxiter, "disp": False})
        pbar.close()
        
        theta_opt = np.asarray(opt.x, float)
        sv_opt = state_from_ansatz(ansatz, theta_opt)
        E_opt  = expval_from_prepared(sv_opt, prepared)
        
        # Add final snapshot
        final_snapshot = {
            'step': step_count - 1,
            'theta': np.copy(theta_opt),
            'state': sv_opt.copy(),
            'energy': E_opt,
            'cost': E_opt + beta_current * sum(overlaps_squared(sv_opt, prev_states))
        }
        hist["snapshots"].append(final_snapshot)
        
        return E_opt, sv_opt, theta_opt, hist

    # Run multi-start optimization for each level
    for m in range(k_levels):
        beta_current = float(beta)
        trials = []
        
        for restart_idx in range(n_restarts):
            x0 = np.random.uniform(-0.25, 0.25, size=params_per)
            trial_result = one_opt_with_snapshots(x0, beta_current, m)
            trials.append(trial_result)
        
        # Select best trial
        trials.sort(key=lambda t: t[0])
        E_opt, sv_opt, theta_opt, hist = trials[0]
        
        results["energies"].append(E_opt)
        results["states"].append(sv_opt)
        results["params"].append(theta_opt)
        results["hist"].append(hist)
        prev_states.append(sv_opt)
        
        if verbose:
            print(f"[VQD] level {m}: E = {E_opt:.8f} (best of {n_restarts} starts)")
            print(f"  Captured {len(hist['snapshots'])} snapshots")
    
    return results


def generate_correlation_snapshots(J2=0.22, J1=1.0, reps=2, snapshot_interval=50, 
                                 save_dir="correlation_snapshots", lattice_size="L1"):
    """
    Generate correlation heatmaps for snapshots during VQD optimization for specific J2.
    
    Args:
        J2: J2 coupling strength
        J1: J1 coupling strength  
        reps: Number of ansatz repetitions
        snapshot_interval: Save snapshot every N steps
        save_dir: Directory to save heatmap images
        lattice_size: "L1", "L2", or "L4"
    """
    # Create save directory
    os.makedirs(save_dir, exist_ok=True)
    
    # Select lattice
    if lattice_size == "L1":
        pos, edges = lieb_L1()
    elif lattice_size == "L2":
        pos, edges = lieb_L2()
    elif lattice_size == "L4":
        pos, edges = lieb_L4()
    else:
        raise ValueError(f"Unknown lattice_size: {lattice_size}")
    
    print(f"=== Generating Correlation Snapshots for J2={J2:.3f} on {lattice_size} lattice ===")
    
    # Build ansatz and Hamiltonian
    ans_spin = SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=reps)
    H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=J1, J2=J2)
    
    # Run VQD with snapshots
    results = vqd_solve_with_snapshots(
        ans_spin, H_spin, k_levels=1, beta=30.0, maxiter=500,
        method="COBYLA", n_restarts=6, snapshot_interval=snapshot_interval,
        save_dir=save_dir, verbose=True
    )
    
    # Extract snapshots from the ground state optimization
    snapshots = results["hist"][0]["snapshots"]
    
    print(f"Generating {len(snapshots)} correlation heatmaps...")
    
    # Generate heatmap for each snapshot
    for i, snapshot in enumerate(snapshots):
        step = snapshot['step']
        state = snapshot['state']
        energy = snapshot['energy']
        
        # Build correlation matrix
        mat, labels = build_correlation_matrix(state, pos)
        
        # Create filename
        filename = f"{save_dir}/corr_heatmap_J2_{J2:.3f}_step_{step:04d}.png"
        
        # Plot and save heatmap
        plot_correlation_heatmap(
            mat, labels, edges,
            title=f"<S·S> Heatmap J2={J2:.3f} (Step {step}, E={energy:.6f})",
            savepath=filename,
            mark_edges=True
        )
        
        if i % 5 == 0:  # Progress update every 5 heatmaps
            print(f"  Generated heatmap {i+1}/{len(snapshots)}: step {step}")
    
    print(f"All correlation heatmaps saved to {save_dir}/")
    return results, snapshots


def plot_optimization_summary(snapshots, J2=0.22, save_dir="correlation_snapshots"):
    """
    Plot summary of optimization progress showing energy vs step.
    """
    steps = [s['step'] for s in snapshots]
    energies = [s['energy'] for s in snapshots]
    costs = [s['cost'] for s in snapshots]
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    
    # Energy vs steps
    ax1.plot(steps, energies, 'b-o', markersize=3)
    ax1.set_ylabel('Energy')
    ax1.set_title(f'VQD Optimization Progress (J2={J2:.3f})')
    ax1.grid(True, alpha=0.3)
    
    # Cost vs steps  
    ax2.plot(steps, costs, 'r-o', markersize=3)
    ax2.set_ylabel('Cost (Energy + β×Overlap)')
    ax2.set_xlabel('Optimization Step')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    summary_file = f"{save_dir}/optimization_summary_J2_{J2:.3f}.png"
    plt.savefig(summary_file, dpi=150, bbox_inches='tight')
    plt.show()
    
    print(f"Optimization summary saved to {summary_file}")


if __name__ == "__main__":
    # Generate correlation snapshots for J2=0.22
    results, snapshots = generate_correlation_snapshots(
        J2=0.22, J1=1.0, reps=2, snapshot_interval=50,
        save_dir="correlation_snapshots_J2_0.22", lattice_size="L1"
    )
    
    # Plot optimization summary
    plot_optimization_summary(
        snapshots, J2=0.22, 
        save_dir="correlation_snapshots_J2_0.22"
    )
    
    print(f"Final ground state energy: {results['energies'][0]:.8f}")
    print(f"Total snapshots captured: {len(snapshots)}")