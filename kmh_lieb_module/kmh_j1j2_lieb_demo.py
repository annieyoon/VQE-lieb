from kmh_j1j2_lieb_aer import *


# ===== Demos (energies + iteration/cost convergence + depth sweeps) =====
# L=1
#res_spin_L2 = demo_spin_L2(J1=1.0, J2=0.30, reps=2)

# === # 

res_kmh_L1  = demo_kmh_L2(t=1.0, tp=0.2, lambda_SO=0.1, U=2.0, reps=2)

# === #

# ===== Spin-only J2 scans (run after demos) =====
scan_L1, ana_L1 = run_spin_only_L1(J1=1.0, reps=2)
