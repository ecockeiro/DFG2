#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  1 19:32:37 2025

@author: everson
"""

# Item 3 — Ekman com Av constante e comparação com solução clássica
import numpy as np
import matplotlib.pyplot as plt

# --- Constantes físicas e parâmetros do experimento ---
rho = 1027.0                     # densidade [kg/m³]
lat = -25.0                      # latitude [graus] (25°S)
Omega = 7.2921159e-5             # rotação da Terra [s^-1]
f = 2 * Omega * np.sin(np.deg2rad(lat))
s = np.sign(f)                   # número hemisférico (-1 no HS, +1 no HN)
f_abs = abs(f)

Av = 0.5e-2                      # Av constante [m²/s] (item 3)
tau0 = 0.1                       # tensão de cisalhamento [N/m²] (valor típico)
dz = 0.2                         # passo vertical [m]

# Espessura de Ekman e profundidade de repouso
HE = np.sqrt(2 * Av / f_abs)
HB = 5 * HE

# Grade vertical (de -HB a 0)
z = np.arange(-HB, 0 + dz, dz)
N = len(z)

# --- Montagem do sistema linear A V = S (forma do enunciado) ---
A = np.zeros((N, N), dtype=complex)
S = np.zeros(N, dtype=complex)

# Fundo (Dirichlet): V1 = 0
A[0, 0] = 1.0
S[0] = 0.0

# Pontos internos
for j in range(1, N - 1):
    A[j, j - 1] = -1.0
    A[j, j]     = 2.0 + 1j * (s * f_abs * dz**2 / Av)
    A[j, j + 1] = -1.0
    S[j] = 0.0

# Superfície (fluxo imposto): V_N - V_{N-1} = (2 dz / (rho (Av_N + Av_{N-1}))) tau0
A[-1, -2] = -1.0
A[-1, -1] =  1.0
S[-1] = (2 * dz / (rho * (Av + Av))) * tau0  # Av constante

# --- Resolver sistema ---
V_num = np.linalg.solve(A, S)
u_num = V_num.real
v_num = V_num.imag

# --- Solução analítica clássica (Av constante) ---
delta = np.sqrt(2 * Av / f_abs)           # HE
lam = (1.0 + 1j * s) / delta              # autovalor (decadente p/ z<0)
V_analytic = (tau0 / (rho * Av)) * (1.0 / lam) * np.exp(lam * z)  # C = tau0/(rho A lam)

u_ana = V_analytic.real
v_ana = V_analytic.imag

# --- Plots: u(z), v(z) e hodógrafo ---
# 1) u(z)
plt.figure()
plt.plot(u_num, z, label='u numérico')
plt.plot(u_ana, z, linestyle='--', label='u analítico')
plt.xlabel('u [m/s]')
plt.ylabel('z [m]')
plt.title('Perfil u(z) — Av constante')
plt.legend()
plt.gca()
plt.tight_layout()
# plt.savefig('/mnt/data/ekman_u_item3.png', dpi=200)
plt.close()

# 2) v(z)
plt.figure()
plt.plot(v_num, z, label='v numérico')
plt.plot(v_ana, z, linestyle='--', label='v analítico')
plt.xlabel('v [m/s]')
plt.ylabel('z [m]')
plt.title('3) Perfil v(z) — Av constante')
plt.legend()
plt.gca()
plt.tight_layout()
# plt.savefig('/mnt/data/ekman_v_item3.png', dpi=200)
plt.show()
plt.close()

# 3) Hodógrafo (u vs v)
plt.figure()
plt.plot(u_num, v_num, label='Numérico')
plt.plot(u_ana, v_ana, linestyle='--', label='Analítico')
plt.xlabel('u [m/s]')
plt.ylabel('v [m/s]')
plt.title('3) Hodógrafo de Ekman — Av constante')
plt.axis('equal')
plt.legend()
plt.tight_layout()
# plt.savefig('/mnt/data/ekman_hodo_item3.png', dpi=200)
plt.show()
plt.close()

# --- Cálculos auxiliares para checagens ---
U0_num = abs(V_num[-1])
U0_ana = abs(V_analytic[-1])
theta0_num = np.degrees(np.arctan2(v_num[-1], u_num[-1]))
theta0_ana = np.degrees(np.arctan2(v_ana[-1], u_ana[-1]))

# Transporte de Ekman integrado (regra do trapézio)
M_num_x = np.trapz(u_num, z)   # ~ integral u dz
M_num_y = np.trapz(v_num, z)   # ~ integral v dz
M_mod = np.sqrt(M_num_x**2 + M_num_y**2)
M_teor = abs(tau0) / (rho * f_abs)        # |M_E| teórico

summary = {
    'N': N,
    'HE[m]': HE,
    'HB[m]': HB,
    'U0_num[m/s]': U0_num,
    'U0_ana[m/s]': U0_ana,
    'theta0_num[deg]': theta0_num,
    'theta0_ana[deg]': theta0_ana,
    'M_num_x[m2/s]': M_num_x,
    'M_num_y[m2/s]': M_num_y,
    '|M_num|[m2/s]': M_mod,
    '|M_teor|[m2/s]': M_teor
}

summary
