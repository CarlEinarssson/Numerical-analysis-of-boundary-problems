#task 4
import numpy as np
import scipy as sp
import scipy.linalg
import matplotlib . pyplot as plt
from task2 import Dirichlet, BC, Neumann, FDMd2dx2
from scipy import sparse


def FDMSturmLiouville(L, BCleft, BCright, q, N=100):
    dx, grid, A, BCcorr = FDMd2dx2(L, BCleft, BCright, N)

    A = A - sparse.diags(q(grid), format="csr")

    return dx, grid, A, BCcorr


