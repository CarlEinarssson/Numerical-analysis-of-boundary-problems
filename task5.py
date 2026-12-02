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

    print(f"Energier för potentialen V = {q.__name__}:")

    # Vågfunktioner
    plt.figure()

    for i in range(6):
        psi = eigenvecs[:, i]

        if q == V_0: #analytisk lösning för V = 0
            psi_exact = np.sin((i + 1) * np.pi * grid)
            psi_exact /= np.sqrt(np.sum(psi_exact**2) / len(psi_exact))
            #if np.dot(psi, psi_exact) < 0: #fråga om denna rad!!
                #psi = -psi
        
        psi = psi / np.sqrt(np.sum(psi**2) / len(psi))
        psi = np.concatenate(([0], psi, [0]))

        plt.plot(x_plot, E[i] + C*psi, label=f"Tillstånd {i + 1}")
        if q == V_0:
            plt.plot(grid, E[i] + C*psi_exact, ":", color="black", label=f"Analytisk för n = {i+1}")
        plt.axhline(E[i], color="gray", linestyle="--", linewidth=0.7)
        print(f"Energi {i + 1}: {E[i]:.8g}")

    plt.xlabel("x")
    plt.ylabel(r"$E_k + C\psi_k(x)$")
    plt.legend()
    plt.title("Vågfunktioner vid respektive energinivå")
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
    plt.title("Sannolikhetstätheter och potential")
    plt.grid(True)
    plt.show()


#5.2

def V_0(x):
    return np.zeros_like(x)

schrod_solv(0, 0, 1, 499, V_0)


#5.3

def V_1(x):
    return 700*(0.5 - np.abs(x - 0.5))

def V_2(x):
    return 800*np.sin(np.pi*x)**2

def V_goof(x):
    return 1000*np.abs(np.exp(x))

def V_trip(x):
    return 3000*np.cos(3*np.pi*x)**2


#schrod_solv(0, 0, 1, 499, V_1)
#schrod_solv(0, 0, 1, 499, V_2)

#schrod_solv(0, 0, 1, 499, V_goof)
#schrod_solv(0, 0, 1, 499, V_trip)




# python task5.py

#---------------------------------------------------------------------------------

"""
Tunneleffekter kan observeras, extra tydligt i den med V = V_2.
Ett douplet state kan ses för tillstånd 1 och 2 för V = V_1 och två stycken
douplets kan ses för V = V_2. V_trip hittade jag med lite hjälp av chatten,
där kan man se två triple states.

"""
