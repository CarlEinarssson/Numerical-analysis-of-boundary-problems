#task 5

import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib . pyplot as plt
from task2 import Dirichlet, BC, Neumann, FDMd2dx2
from task4 import FDMSturmLiouville, solver
from scipy import sparse

#5.1
# p = 1 igen, q = är godtycklig 

def schrod_solv(y_0, yprim_1, L, N, q):
    grid, eigenvals, eigenvecs, dx = solver(y_0, yprim_1, L, N, q)

    plt.figure()
    for i in range(6):
        psi = eigenvecs[:, i]
        psi = psi / np.sqrt(np.sum(psi**2) / len(psi))
        plt.plot(grid, psi, label=f"Tillstånd {i + 1} med egenvärde {eigenvals[i]}")
        print(f"Egenvärde {i+1}: {eigenvals[i]}")

    plt.xlabel("x")
    plt.ylabel(r"$E_k + C\psi_k(x)$")
    plt.legend()
    plt.grid(True)
    plt.show()



