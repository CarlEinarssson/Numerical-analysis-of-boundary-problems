#task 5

import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib . pyplot as plt
from task2 import Dirichlet, BC, Neumann, FDMd2dx2
from task4 import FDMSturmLiouville
from scipy import sparse

#5.1
# p = 1 igen, q = är godtycklig 

def schrod_solv(y_0, y_1, L, N, q):
    dx, grid, A, BCcorr = FDMSturmLiouville(L, Dirichlet(y_0), Dirichlet(y_1), q, N)
    eigenvals, eigenvecs = sp.linalg.eig(A)
    
    # sorterar egenvärden
    idx = np.argsort(np.abs(eigenvals))
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]

    E = -eigenvals.real
    C, D = 10, 10  # Skalning för att kurvorna ska synas
    x_plot = np.concatenate(([0], grid, [L]))

    # Vågfunktioner
    plt.figure()

    for i in range(6):
        psi = eigenvecs[:, i]
        psi = psi / np.sqrt(np.sum(psi**2) / len(psi))
        psi = np.concatenate(([0], psi, [0]))

        plt.plot(x_plot, E[i] + C*psi, label=f"Tillstånd {i + 1}")
        plt.axhline(E[i], color="gray", linestyle="--", linewidth=0.7)
        print(f"Energi {i + 1}: {E[i]:.8g}")

    plt.xlabel("x")
    plt.ylabel(r"$E_k + C\psi_k(x)$")
    plt.legend()
    plt.grid(True)

    # Sannolikhetstätheter
    plt.figure()

    for i in range(6):
        psi = eigenvecs[:, i]
        psi = psi / np.sqrt(np.sum(psi**2) / len(psi))
        psi = np.concatenate(([0], psi, [0]))

        plt.plot(x_plot, E[i] + D*psi**2, label=f"Tillstånd {i + 1}")
        plt.axhline(E[i], color="gray", linestyle="--", linewidth=0.7)

    plt.plot(grid, q(grid), "k--", label="V(x)")
    plt.xlabel("x")
    plt.ylabel(r"$E_k + D|\psi_k(x)|^2$")
    plt.legend()
    plt.grid(True)
    plt.show()

def V(x):
    #return 200*x**3
    return np.zeros_like(x)


schrod_solv(0, 0, 1, 499, V)


