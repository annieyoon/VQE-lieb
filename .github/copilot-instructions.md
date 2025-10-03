# VQE-lieb Project Copilot Instructions

This project implements Variational Quantum Eigensolvers (VQE/VQD) for studying the **Kane-Mele-Hubbard (KMH)** and **J1-J2 spin models** on Lieb lattices using Qiskit.

## Project Architecture

### Core Physics Models
- **KMH (Kane-Mele-Hubbard)**: Spinful fermions with tight-binding (TB), spin-orbit coupling (SOC), and Hubbard interactions
- **J1-J2 Spin Model**: Nearest-neighbor (J1) and next-nearest-neighbor (J2) Heisenberg spin interactions on Lieb geometry

### Key Directory Structure
```
kmh_lieb/                    # Original implementations (notebooks + .py modules)
kmh_lieb_module/             # Refactored modular versions with improved VQD algorithms
├── kmh_j1j2_lieb.py        # Core: Statevector-based VQD (Nelder-Mead default)
├── kmh_j1j2_lieb_aer.py    # Qiskit Estimator/Primitives-based VQD (COBYLA default)  
├── kmh_j1j2_lieb_correlation.py # Spin correlation analysis tools
└── *_demo.py, *_test.py    # Demo scripts and test harnesses
ssvqe/                      # Subspace-search VQE for flatband physics
```

### Critical Data Flows

1. **Lattice Definition**: `lieb_L1()`, `lieb_L2()`, `lieb_L4()` → positions dict, edges list
2. **Hamiltonian Building**: 
   - KMH: `build_KMH_pauli()` → Jordan-Wigner fermion-to-qubit mapping
   - J1-J2: `build_J1J2_spin_pauli()` → direct spin operators
3. **VQD Execution**: `vqd_auto()` → auto-detects ansatz type → calls appropriate solver

## Ansatz Classes & Conventions

### SpinJ1J2SymAnsatz (Spin-Only)
- **Parameters**: `reps * len(order)` where `order = ["J1_h", "J1_v", "J2_dA", "J2_dB"]`
- **Circuit Structure**: Per rep: [J1_horizontal] → [J1_vertical] → [J2_diagonalA] → [J2_diagonalB]
- **Flags**: `spin_only_flag=True`, `fermion_only_flag=False`

### HybridVQDAnsatz (KMH/Mixed)
- **Parameters**: `reps * len(active_order)` for TB_NN, TB_NNN, SOC, Hubbard, J1, J2 terms
- **Modes**: Set `fermion_only=True` for pure KMH, `spin_only=True` for pure J1-J2
- **Flags**: Based on constructor parameters

### VQD Algorithm Patterns
```python
# Auto-detection workflow
vqd_auto(ansatz, H, k_levels=3, use_restarts=True)
# → detects ansatz.spin_only_flag/fermion_only_flag
# → applies appropriate defaults (spin: β=30, fermion: β=8)
# → calls vqd_solve_restarts() or vqd_solve()
```

## Development Workflows

### Running VQD Experiments
```python
# Standard pattern for L=1,2,4 lattices
pos1, E1 = lieb_L1()  # pos=positions dict, E1=edges list
ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=1.0, J2=0.3, reps=2)
H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=1.0, J2=J2)
res = vqd_auto(ans_spin, H_spin, k_levels=3, use_restarts=True)
```

### Demo Functions Convention
- `demo_spin_L{1,2,4}(J1, J2, reps)`: J1-J2 model demos
- `demo_kmh_L{1,2,4}(t, tp, lambda_SO, U, reps)`: KMH model demos  
- All demos return VQD results dict with `["energies", "states", "params", "hist"]`

### Module Variants
- **`kmh_lieb_module/kmh_j1j2_lieb.py`**: Statevector simulation (faster, exact)
- **`kmh_lieb_module/kmh_j1j2_lieb_aer.py`**: Qiskit Estimator/Primitives (realistic backend simulation)
- **`kmh_lieb/noisy_*.py`**: Includes noise modeling via Estimator

## Optimization & Solver Configuration

### VQD Deflation Parameters
- **β**: Penalty strength (spin: 30.0, fermion: 8.0)
- **n_restarts**: Multi-start optimization (spin: 6-10, fermion: 4-8)
- **method**: `"Nelder-Mead"` (statevector), `"COBYLA"` (primitives-based)

### Convergence Monitoring
Use `report_convergence_and_depth()` for ansatz depth vs quality analysis:
```python
report_convergence_and_depth(
    name="J1-J2 (L=2)",
    res_at_reps=current_results,
    build_ansatz_fn=lambda p: SpinJ1J2SymAnsatz(pos, edges, J1=J1, J2=J2, reps=p),
    build_H_fn=lambda: H_spin,
    reps_list=[1,2,3,4],
    k_levels=3
)
```

## Qiskit Integration Patterns

### Jordan-Wigner Fermion Encoding
- **Mode ordering**: `p = 2*site + spin` (spin: 0=↑, 1=↓)
- **Pauli construction**: Use `jw_hopping_real()`, `jw_hopping_imag()` for TB/SOC terms
- **State preparation**: `state_from_ansatz(ansatz, thetas)` handles seed circuit + ansatz

### Circuit Building
```python
# Seed circuits for better initialization
seed = get_seed_circuit(ansatz)  # Auto-detects based on ansatz flags
# Combines seed + variational layers
full_circuit = state_from_ansatz(ansatz, optimal_params)
```

## Testing & Analysis

### Correlation Analysis
```python
# Spin-spin correlations
from kmh_j1j2_lieb_correlation import build_correlation_matrix, plot_correlation_heatmap
mat, labels = build_correlation_matrix(ground_state, positions)
plot_correlation_heatmap(mat, labels, edges, title="<S·S> Correlations")
```

### Parameter Sweeps
Use `run_spin_scan()` or `sweep_J2_and_save()` for systematic J2 parameter studies with automatic figure generation.

## Common Pitfalls

1. **Ansatz Detection**: Ensure ansatz classes implement `spin_only_flag`/`fermion_only_flag` properties for `vqd_auto()`
2. **Parameter Counting**: `ansatz.num_parameters()` must match `len(thetas)` in `build(thetas)`
3. **Lattice Consistency**: Always pass same `(pos, edges)` to ansatz and Hamiltonian builders
4. **VQD β Tuning**: Use higher β (20-30) for challenging excited states, lower β (5-10) for ground states