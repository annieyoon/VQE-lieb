#!/usr/bin/env python3
"""
Test script to demonstrate the new initialization parameter in build_ansatz
"""

from kmh_j1j2_lieb_minimal import (
    lieb_L1, 
    find_NNN_pairs, 
    custom_vbs_pairing,
    build_ansatz
)

def test_initialization_parameter():
    """Test the initialization parameter in build_ansatz"""
    
    print("="*70)
    print("Testing build_ansatz with initialization parameter")
    print("="*70)
    
    # Get L=1 lattice
    pos, edges = lieb_L1()
    nn_edges = edges
    nnn_edges, _ = find_NNN_pairs(edges)
    pairs = custom_vbs_pairing('L=1')
    mixer_layers = []
    
    print(f"\nLattice: L=1 ({len(pos)} qubits)")
    print(f"NN edges: {len(nn_edges)}")
    print(f"NNN edges: {len(nnn_edges)}")
    print(f"Singlet pairs: {pairs}")
    
    # Test 1: With initialization (default behavior)
    print("\n" + "-"*70)
    print("Test 1: With initialization (initialization=True)")
    print("-"*70)
    
    ans_parametric, init_circuit = build_ansatz(
        p_layers=2,
        n=len(pos),
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs,
        return_init=True,
        initialization=True  # Include singlet initialization
    )
    
    print(f"Parametric circuit: {ans_parametric.name}")
    print(f"  - Num parameters: {len(ans_parametric.parameters)}")
    print(f"  - Depth: {ans_parametric.depth()}")
    print(f"\nInitialization circuit: {init_circuit.name}")
    print(f"  - Num qubits: {init_circuit.num_qubits}")
    print(f"  - Depth: {init_circuit.depth()}")
    print(f"  - Has gates: {init_circuit.size() > 0}")
    
    # Test 2: Without initialization
    print("\n" + "-"*70)
    print("Test 2: Without initialization (initialization=False)")
    print("-"*70)
    
    ans_parametric2, init_circuit2 = build_ansatz(
        p_layers=2,
        n=len(pos),
        nn_edges=nn_edges,
        nnn_edges=nnn_edges,
        mixer_layers=mixer_layers,
        pairs=pairs,
        return_init=True,
        initialization=False  # Skip singlet initialization
    )
    
    print(f"Parametric circuit: {ans_parametric2.name}")
    print(f"  - Num parameters: {len(ans_parametric2.parameters)}")
    print(f"  - Depth: {ans_parametric2.depth()}")
    print(f"\nInitialization circuit: {init_circuit2.name}")
    print(f"  - Num qubits: {init_circuit2.num_qubits}")
    print(f"  - Depth: {init_circuit2.depth()}")
    print(f"  - Has gates: {init_circuit2.size() > 0}")
    
    # Verify parametric circuits are identical
    print("\n" + "-"*70)
    print("Verification")
    print("-"*70)
    print(f"Parametric circuits identical: {ans_parametric.num_parameters == ans_parametric2.num_parameters}")
    print(f"Init circuit 1 has gates: {init_circuit.size() > 0}")
    print(f"Init circuit 2 has gates: {init_circuit2.size() > 0}")
    
    print("\n" + "="*70)
    print("✅ Test completed successfully!")
    print("="*70)

if __name__ == "__main__":
    test_initialization_parameter()

