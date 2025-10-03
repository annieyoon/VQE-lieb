import numpy as np

w = 0.037 #0.025
d = 0.123 #0.119
L = 0.1
M = 0.022
D = 0.0015 #0.001
r = 7.5e-4
NHC = 280 #128
R = (0.12 + 0.135) / 2
iHC = 1 #2.00
mu0 = 4e-7 * np.pi
g = 9.81
N = 6 #1


answer = (
    (4 / 5) ** (3 / 2) * mu0 * N * NHC * iHC * w * d / R / (M * g * (r + D / 2)) * L
)


print(answer * 1e3, "mm/A")
print(answer, "m/A")
