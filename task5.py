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

    plt.figure()
    for i in range(6):
        psi = eigenvecs[:, i]
        psi = psi / np.sqrt(np.sum(psi**2) / len(psi))
        plt.plot(grid, psi, label=f"Tillstånd {i + 1}")
        print(f"Egenvärde {i+1}: {eigenvals[i].real}")

    plt.xlabel("x")
    plt.ylabel(r"$E_k + C\psi_k(x)$")
    plt.legend()
    plt.grid(True)
    plt.show()


def V(x):
    return x**3

plt.figure()
V_x = np.linspace(0, 1, 500)
plt.plot(V_x, V(V_x))
plt.xlabel("x")
plt.ylabel("V(x)")
plt.legend()
plt.grid(True)
plt.show()

schrod_solv(0, 0, 1, 499, V)


