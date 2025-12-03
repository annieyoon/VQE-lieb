#!/usr/bin/env python3
"""Debug script to check ansatz parameter counts"""

from kmh_j1j2_lieb_minimal import (
    lieb_L1, 
    find_NNN_pairs, 
    custom_vbs_pairing,
    build_ansatz
)

pos, edges = lieb_L1()
nn_edges = edges
nnn_edges, _ = find_NNN_pairs(edges)
pairs = custom_vbs_pairing('L=1')
mixer_layers = []
reps = 2

print("="*70)
print("Checking ansatz parameter counts")
print("="*70)

# Build parametric only
ans_parametric, _ = build_ansatz(
    p_layers=reps,
    n=len(pos),
    nn_edges=nn_edges,
    nnn_edges=nnn_edges,
    mixer_layers=mixer_layers,
    pairs=pairs,
    return_init=True,
    initialization=False
)

print(f"\nParametric ansatz (no init):")
print(f"  Num parameters: {ans_parametric.num_parameters}")
print(f"  Depth: {ans_parametric.depth()}")

# Build with initialization
ans_parametric2, init_circuit = build_ansatz(
    p_layers=reps,
    n=len(pos),
    nn_edges=nn_edges,
    nnn_edges=nnn_edges,
    mixer_layers=mixer_layers,
    pairs=pairs,
    return_init=True,
    initialization=True
)

print(f"\nParametric ansatz (with init):")
print(f"  Num parameters: {ans_parametric2.num_parameters}")
print(f"  Depth: {ans_parametric2.depth()}")

print(f"\nInit circuit:")
print(f"  Num parameters: {init_circuit.num_parameters}")
print(f"  Depth: {init_circuit.depth()}")

# Combined
ans_full = init_circuit.compose(ans_parametric2)
print(f"\nCombined (init + parametric):")
print(f"  Num parameters: {ans_full.num_parameters}")
print(f"  Depth: {ans_full.depth()}")

print("\n" + "="*70)
print("CONCLUSION:")
print("="*70)
print(f"All ansatz should have {ans_parametric.num_parameters} parameters")
print(f"Init circuit adds 0 parameters (just prepares initial state)")

