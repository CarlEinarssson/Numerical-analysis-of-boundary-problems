import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib . pyplot as plt
from task2 import Dirichlet, BC, Neumann, FDMd2dx2
from scipy import sparse

def f(x):
    return x**2
    
(dx, grid, A, BCcorr) = FDMd2dx2(3, Dirichlet(2), Dirichlet(1), 100)

RHS = f(grid) - BCcorr
u = sparse.linalg.spsolve(A, RHS)

print(u)