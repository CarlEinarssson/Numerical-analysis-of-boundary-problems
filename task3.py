#task 3 , beam
import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib.pyplot as plt

from task2 import Dirichlet, Neumann, FDMd2dx2


L = 10.0           
E = 1.9e11         
q = -50.0e3   
N = 999            

bc_M_left  = Dirichlet(0)
bc_M_right = Dirichlet(0)
bc_u_left  = Dirichlet(0) 
bc_u_right = Dirichlet(0)

dx, x, A, BCcorr_M = FDMd2dx2(L, bc_M_left, bc_M_right, N=N)
M = np.linalg.solve(A, q - BCcorr_M)

#  u'' = M(x) / (E * I(x))
#I = 1e-3 * (3.0 - 2.0 * np.cos(np.pi * x / L) ** 12)
I = 3e-3
_, _, A, BCcorr_u = FDMd2dx2(L, bc_u_left, bc_u_right, N=N)
u = np.linalg.solve(A, M / (E * I) - BCcorr_u)

x_full = np.concatenate(([0.0], x, [L]))
u_full = np.concatenate(([bc_u_left.value], u, [bc_u_right.value]))

mid_index = (N + 1) // 2
u_mid = u_full[mid_index]


plt.figure(figsize=(8, 4.5))
plt.plot(x_full, u_full * 1e3, linewidth=2, label="Deflection $u(x)$")
plt.axhline(0, color="black", linewidth=0.8, linestyle="--")
plt.plot(x_full[mid_index], u_mid * 1e3, "ro", label=f"Midpoint: {u_mid * 1e3:.8g} mm")
plt.xlabel(" $x$ (m)")
plt.ylabel(" $u(x)$ (mm)")
plt.xlim(0, L)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()