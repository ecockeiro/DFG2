#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  1 19:27:45 2025

@author: everson
"""

import numpy as np
import matplotlib.pyplot as plt
# Constantes físicas
rho = 1027.0                # densidade da água [kg/m³]
f0  = -2 * 7.292e-5 * np.sin(np.deg2rad(25))  # Coriolis em 25°S
s   = np.sign(f0)           # número hemisférico (-1 no hemisfério sul)
f0  = abs(f0)
tau0 = 0.1                  # tensão de cisalhamento [N/m²]

# Domínio vertical
Av0 = 0.5e-2                # viscosidade turbulenta constante [m²/s]
HE  = np.sqrt(2 * Av0 / f0) # espessura de Ekman
HB  = 5 * HE                # profundidade de repouso
dz  = 0.2                   # passo vertical [m]
z   = np.arange(-HB, 0 + dz, dz)
N   = len(z)

# Matriz tridiagonal e vetor fonte
A = np.zeros((N, N), dtype=complex)
S = np.zeros(N, dtype=complex)

# --- Condição de contorno inferior ---
A[0, 0] = 1.0       # V1 = 0
S[0] = 0.0

# --- Pontos internos ---
for j in range(1, N - 1):
    A[j, j - 1] = -1
    A[j, j]     = 2 + 1j * (s * f0 * dz**2 / Av0)
    A[j, j + 1] = -1
    S[j] = 0.0

# --- Condição de contorno superior ---
A[-1, -2] = -1
A[-1, -1] = 1
S[-1] = (2 * dz / (rho * (Av0 + Av0))) * tau0  # Eq. (7)

V = np.linalg.solve(A, S)
u = np.real(V)
v = np.imag(V)

plt.figure()
plt.plot(u, z, label='u (real)')
plt.plot(v, z, label='v (imag)')
plt.xlabel('Velocidade [m/s]')
plt.ylabel('z [m]')
plt.legend()
plt.title('2) Perfil de Ekman (Av constante)')
plt.gca()
plt.show()

plt.figure()
plt.plot(u, v)
plt.xlabel('u [m/s]')
plt.ylabel('v [m/s]')
plt.title('2) Hodógrafo de Ekman')
plt.axis('equal')
plt.show()