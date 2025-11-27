"""
Debug script to check ansatz circuit structure
"""

from kmh_j1j2_lieb import *

# Get L=1 lattice
pos, edges = pos1, E1
nn_edges = edges
nnn_edges, _ = find_NNN_pairs(edges)

# Define mixer layers and pairs for L=1
mixer_layers = [[(0,1), (5,6)],
                [(0,3), (2,4)],
                [(1,2), (6,7)],
                [(3,5), (4,7)]]

pairs = custom_vbs_pairing('L=1')

# Build ansatz
reps = 3
ans_parametric, init_circuit = build_ansatz(
    p_layers=reps,
    n=len(pos),
    nn_edges=nn_edges,
    nnn_edges=nnn_edges,
    mixer_layers=mixer_layers,
    pairs=pairs,
    return_init=True
)

# Combine
ans_full = init_circuit.compose(ans_parametric)

print("="*70)
print("CIRCUIT ANALYSIS")
print("="*70)

print(f"\nInit circuit:")
print(f"  - Num qubits: {init_circuit.num_qubits}")
print(f"  - Num parameters: {init_circuit.num_parameters}")
print(f"  - Depth: {init_circuit.depth()}")
print(f"  - Gates: {init_circuit.count_ops()}")

print(f"\nParametric circuit:")
print(f"  - Num qubits: {ans_parametric.num_qubits}")
print(f"  - Num parameters: {ans_parametric.num_parameters}")
print(f"  - Depth: {ans_parametric.depth()}")
print(f"  - Gates: {ans_parametric.count_ops()}")

print(f"\nFull circuit (init + parametric):")
print(f"  - Num qubits: {ans_full.num_qubits}")
print(f"  - Num parameters: {ans_full.num_parameters}")
print(f"  - Depth: {ans_full.depth()}")
print(f"  - Gates: {ans_full.count_ops()}")

print(f"\nParameters in full circuit:")
print(f"  - {ans_full.parameters}")

# Test: evaluate circuit with zero parameters
print("\n" + "="*70)
print("ENERGY TEST WITH ZERO PARAMETERS")
print("="*70)

H_spin, _ = build_J1J2_spin_pauli(pos, edges, J1=1.0, J2=0.3)

# Bind all parameters to zero
if ans_full.num_parameters > 0:
    param_dict = {p: 0.0 for p in ans_full.parameters}
    bound_circuit = ans_full.assign_parameters(param_dict)
else:
    bound_circuit = ans_full

# Get statevector
sv = Statevector.from_label('0'*8).evolve(bound_circuit)

# Calculate energy
E = expectation_sparse(sv, H_spin)
print(f"\nEnergy with θ=0: {E:.8f}")

# Compare with ED
ed_results = ED_energy(H_spin)
print(f"ED ground state: {ed_results['energies'][0]:.8f}")
print(f"Difference: {abs(E - ed_results['energies'][0]):.8f}")

print("\n" + "="*70)
print("CIRCUIT DIAGRAM (first 50 gates)")
print("="*70)
print(ans_full.draw(output='text', fold=-1))

