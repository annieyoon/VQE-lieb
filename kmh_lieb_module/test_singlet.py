"""
Test singlet initialization circuit
"""

from kmh_j1j2_lieb import *

# Test singlet circuit
pairs = [(0, 1), (2, 4), (3, 5), (6, 7)]
init = build_singlet_init(8, pairs)

print("="*70)
print("SINGLET INITIALIZATION TEST")
print("="*70)

# Get statevector
sv = Statevector.from_label('0'*8).evolve(init)

print(f"\nInitial state |00000000>")
print(f"After singlet init:")
print(f"  Statevector shape: {sv.data.shape}")
print(f"  Norm: {np.linalg.norm(sv.data):.8f}")

# Check specific amplitudes
print(f"\n  |00000000>: {abs(sv.data[0b00000000]):.6f}")
print(f"  |01010101>: {abs(sv.data[0b01010101]):.6f}")
print(f"  |10101010>: {abs(sv.data[0b10101010]):.6f}")

# Build Hamiltonian
H_spin, _ = build_J1J2_spin_pauli(pos1, E1, J1=1.0, J2=0.3)

# Calculate energy
E_init = expectation_sparse(sv, H_spin)
print(f"\nEnergy of singlet state: {E_init:.8f}")

# Compare with ED
ed_results = ED_energy(H_spin)
print(f"ED ground state energy: {ed_results['energies'][0]:.8f}")
print(f"Difference: {abs(E_init - ed_results['energies'][0]):.8f}")

# Check individual pair energies
print("\n" + "="*70)
print("INDIVIDUAL PAIR ENERGIES")
print("="*70)

for (i, j) in pairs:
    # Create operator for this pair
    op = SdotS_operator(pos1, i, j, coeff=1.0)
    ev = expectation_sparse(sv, op)
    print(f"  <S_{i} · S_{j}>: {ev:.6f}  (expected: -0.75 for singlet)")

print("\n" + "="*70)
print("CIRCUIT DIAGRAM")
print("="*70)
print(init.draw(output='text'))

