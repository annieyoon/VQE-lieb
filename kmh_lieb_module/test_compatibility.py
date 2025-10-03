#!/usr/bin/env python3
"""
Test script to verify that existing demo codes still work after modifications
"""

from kmh_j1j2_lieb import *

def test_basic_functionality():
    """Test that basic VQD functionality still works"""
    print("Testing basic VQD functionality...")
    
    # Test L1 lattice
    pos1, E1 = lieb_L1()
    print(f"L1 lattice: {len(pos1)} sites, {len(E1)} edges")
    
    # Test spin ansatz
    ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=1.0, J2=0.3, reps=1)
    print(f"Spin ansatz parameters: {ans_spin.num_parameters()}")
    
    # Test Hamiltonian building
    H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=1.0, J2=0.3)
    print(f"Hamiltonian built successfully")
    
    # Test basic VQD (single level, minimal restarts for speed)
    print("Running basic VQD test...")
    res = vqd_auto(ans_spin, H_spin, k_levels=1, 
                   spin_defaults=(dict(beta=30.0, maxiter=50, method="COBYLA", n_restarts=2),
                                dict(beta=30.0, maxiter=50, method="COBYLA")),
                   use_restarts=True, verbose=True, use_multithreading=False)
    
    print(f"VQD completed. Ground state energy: {res['energies'][0]:.6f}")
    print("✓ Basic functionality test PASSED")
    return True

def test_multithreading():
    """Test that multithreading parameter works"""
    print("\nTesting multithreading functionality...")
    
    pos1, E1 = lieb_L1()
    ans_spin = SpinJ1J2SymAnsatz(pos1, E1, J1=1.0, J2=0.3, reps=1)
    H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=1.0, J2=0.3)
    
    # Test with multithreading enabled
    res_mt = vqd_auto(ans_spin, H_spin, k_levels=1,
                      spin_defaults=(dict(beta=30.0, maxiter=50, method="COBYLA", n_restarts=2),
                                   dict(beta=30.0, maxiter=50, method="COBYLA")),
                      use_restarts=True, verbose=True, use_multithreading=True)
    
    print(f"VQD with multithreading completed. Energy: {res_mt['energies'][0]:.6f}")
    print("✓ Multithreading functionality test PASSED")
    return True

if __name__ == "__main__":
    try:
        success1 = test_basic_functionality()
        success2 = test_multithreading()
        
        if success1 and success2:
            print(f"\n🎉 ALL TESTS PASSED! Existing demo codes should work fine.")
        else:
            print(f"\n❌ Some tests failed. Check the implementation.")
            
    except Exception as e:
        print(f"\n❌ TEST FAILED with exception: {e}")
        import traceback
        traceback.print_exc()