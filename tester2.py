import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib . pyplot as plt
from task2 import Dirichlet, BC, Neumann, FDMd2dx2
from scipy import sparse

#task 2.3

L = 5
y_0 = 0 #2
y_L = 25 #1
N = 100

def y_exact(x):
    return np.exp(x) * np.sin(2*np.pi*x) + x**2
    #return y_0 + (y_L - y_0)*x/L + np.sin(np.pi*x/L)

def f(x):
    return np.exp(x) * ((1 - 4*np.pi**2) * np.sin(2*np.pi*x) + 4*np.pi * np.cos(2*np.pi*x)) + 2
    #return -(np.pi/L)**2 * np.sin(np.pi*x/L)
    
(dx, grid, A, BCcorr) = FDMd2dx2(L, Dirichlet(y_0), Dirichlet(y_L), N)

RHS = f(grid) - BCcorr
u = sparse.linalg.spsolve(A, RHS)

error = np.sqrt(np.mean((u - y_exact(grid))**2))
print(error)

grid_plot = np.concatenate(([0], grid, [L]))
u_plot = np.concatenate(([y_0], u, [y_L]))

exact_x_grid = np.linspace(0, L, N+2)
exact_y = y_exact(exact_x_grid)

Ns = [5, 10, 20, 40, 80, 160, 320]

plt.plot(grid_plot, u_plot, label="Numerisk lösning")
plt.plot(exact_x_grid, exact_y, label="Exakt lösning", color="black", linestyle=":")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.show()

errors = []
dxs = []

for N in Ns:
    dx, grid, A, BCcorr = FDMd2dx2(
        L, Dirichlet(y_0), Dirichlet(y_L), N
    )

    RHS = f(grid) - BCcorr
    u = sparse.linalg.spsolve(A, RHS)

    error = np.sqrt(np.mean((u - y_exact(grid))**2))

    dxs.append(dx)
    errors.append(error)

plt.loglog(dxs, errors, "o-", label="RMS-fel")
reference = errors[-1] * (np.asarray(dxs) / dxs[-1])**2
plt.loglog(dxs, reference, "k:", label=r"Referens $\mathcal{O}(dx^2)$")
plt.xlabel("Steglängd dx")
plt.ylabel("RMS-fel")
plt.legend()
plt.grid(True)
plt.show()


