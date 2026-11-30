#task 4
import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib . pyplot as plt
from task2 import Dirichlet, BC, Neumann, FDMd2dx2
from scipy import sparse

#4.2

def FDMSturmLiouville(L, BCleft, BCright, q, N=100):
    dx, grid, A, BCcorr = FDMd2dx2(L, BCleft, BCright, N)

    # operatorn d^2/dx^2 - q(x) i matrisform
    A = A - sparse.diags(q(grid))

    return dx, grid, A, BCcorr


#4.3

def solver(y_0, yprim_1, L, N, q):
    dx, grid, A, BCcorr = FDMSturmLiouville(L, Dirichlet(y_0), Neumann(yprim_1), q, N)
    eigenvals, eigenvecs = sp.linalg.eig(A)

    # sorterar egenvärden
    idx = np.argsort(np.abs(eigenvals))
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]

    return grid, eigenvals, eigenvecs, dx

#4.4
def exact_egvl(n):
    return -((n-1/2)*np.pi)**2


#4.5
exact_eigenvals = exact_egvl(np.array([1, 2, 3]))
N_values = np.array([20, 40, 80, 160, 320, 1000])
errors = np.zeros((len(N_values), 3))

def q_test(x):
    return np.zeros_like(x)

for i, N in enumerate(N_values):
    grid, eigenvals, eigenvecs, dx = solver(0, 0, 1, N, q_test)
    errors[i, :] = np.abs(eigenvals[:3] - exact_eigenvals)

grid, eigenvals, eigenvecs, dx = solver(0, 0, 1, 499, q_test)
print(f"dx = {dx:.8g}")

plt.figure()

for j in range(3):
    plt.loglog(N_values, errors[:, j], "o-",label=f"Egenvärde {j + 1}")
    print(f"lambda_{j + 1} = {eigenvals[j].real:.8g}")

reference = (N_values[0] / N_values)**2
plt.loglog(N_values, reference, "k--", label=r"Referens $N^{-2}$")

plt.xlabel("N")
plt.ylabel(r"Absolutfel $|\lambda_{\Delta x} - \lambda|$")
plt.legend()
plt.show()

#egenmoder

x_plot = np.concatenate(([0], grid))

plt.figure()

for k in range(3):
    # måste lägga till randvärdet u(0) = 0
    mode = np.concatenate(([0], eigenvecs[:, k]))
    plt.plot(x_plot, mode, label=f"Egenmod {k + 1}")

plt.xlabel("x")
plt.ylabel("u(x)")
plt.legend()
plt.grid(True)
plt.show()



