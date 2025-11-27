#!/usr/bin/env python3
"""
Test script to verify ED vs VQD for all lattice sizes (L=1, L=2, L=4)
"""

from verify_ed_vs_vqd import compare_ed_vqd_L1, compare_ed_vqd_L2, compare_ed_vqd_L4

def test_all_lattices():
    """Test all lattice sizes with default parameters"""
    
    print("\n" + "="*80)
    print("Testing ED vs VQD for all lattice sizes")
    print("="*80 + "\n")
    
    # Test parameters
    J1 = 1.0
    J2 = 0.3
    
    # L=1 test (quick)
    print("\n" + "="*80)
    print("Testing L=1 lattice (8 qubits)")
    print("="*80)
    results_L1, _ = compare_ed_vqd_L1(J1=J1, J2=J2, reps=3, save_results=True)
    
    # L=2 test (medium)
    print("\n" + "="*80)
    print("Testing L=2 lattice (13 qubits)")
    print("="*80)
    results_L2, _ = compare_ed_vqd_L2(J1=J1, J2=J2, reps=2, save_results=True)
    
    # L=4 test (slow - use fewer reps)
    print("\n" + "="*80)
    print("Testing L=4 lattice (21 qubits)")
    print("="*80)
    results_L4, _ = compare_ed_vqd_L4(J1=J1, J2=J2, reps=2, save_results=True)
    
    # Summary
    print("\n" + "="*80)
    print("SUMMARY")
    print("="*80)
    
    print(f"\nL=1 Results:")
    print(f"  E0 error: {results_L1['diff']['E0']:.6e}")
    print(f"  E1 error: {results_L1['diff']['E1']:.6e}")
    print(f"  E2 error: {results_L1['diff']['E2']:.6e}")
    print(f"  Status: {'✅ PASS' if results_L1['pass'] else '❌ FAIL'}")
    
    print(f"\nL=2 Results:")
    print(f"  E0 error: {results_L2['diff']['E0']:.6e}")
    print(f"  E1 error: {results_L2['diff']['E1']:.6e}")
    print(f"  E2 error: {results_L2['diff']['E2']:.6e}")
    print(f"  Status: {'✅ PASS' if results_L2['pass'] else '❌ FAIL'}")
    
    print(f"\nL=4 Results:")
    print(f"  E0 error: {results_L4['diff']['E0']:.6e}")
    print(f"  E1 error: {results_L4['diff']['E1']:.6e}")
    print(f"  E2 error: {results_L4['diff']['E2']:.6e}")
    print(f"  Status: {'✅ PASS' if results_L4['pass'] else '❌ FAIL'}")
    
    # Overall status
    all_pass = results_L1['pass'] and results_L2['pass'] and results_L4['pass']
    print("\n" + "="*80)
    if all_pass:
        print("✅ ALL TESTS PASSED!")
    else:
        print("❌ SOME TESTS FAILED")
    print("="*80 + "\n")
    
    return results_L1, results_L2, results_L4


def test_single_lattice(lattice_size='L=1', J1=1.0, J2=0.3, reps=3):
    """Test a single lattice size"""
    from verify_ed_vs_vqd import compare_ed_vqd
    
    print(f"\n{'='*80}")
    print(f"Testing {lattice_size} lattice")
    print(f"Parameters: J1={J1}, J2={J2}, reps={reps}")
    print(f"{'='*80}\n")
    
    results, save_paths = compare_ed_vqd(lattice_size, J1=J1, J2=J2, reps=reps, save_results=True)
    
    print(f"\n{'='*80}")
    print(f"Results for {lattice_size}:")
    print(f"  E0 error: {results['diff']['E0']:.6e}")
    print(f"  E1 error: {results['diff']['E1']:.6e}")
    print(f"  E2 error: {results['diff']['E2']:.6e}")
    print(f"  Status: {'✅ PASS' if results['pass'] else '❌ FAIL'}")
    print(f"{'='*80}\n")
    
    return results


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        # Test single lattice
        lattice = sys.argv[1]
        J1 = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
        J2 = float(sys.argv[3]) if len(sys.argv) > 3 else 0.3
        reps = int(sys.argv[4]) if len(sys.argv) > 4 else 3
        
        test_single_lattice(lattice, J1, J2, reps)
    else:
        # Test all lattices
        print("\nRunning comprehensive test for all lattice sizes...")
        print("This may take 30-60 minutes depending on your system.\n")
        
        response = input("Continue? (y/n): ")
        if response.lower() == 'y':
            test_all_lattices()
        else:
            print("Test cancelled.")

