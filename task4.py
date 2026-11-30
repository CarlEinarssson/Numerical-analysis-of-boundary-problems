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

def solver(y_0, y_1, L, N):
    dx, grid, A, BCcorr = FDMSturmLiouville(L, Dirichlet(y_0), Neumann(y_1), N)
    eigenvals, eigenvecs = sp.linalg.eig(A)

    # sorterar egenvärden
    idx = np.argsort(np.abs(eigenvals))
    eigenvals = eigenvals[idx]
    eigenvecs = eigenvecs[:, idx]

    return grid, eigenvals, eigenvecs

