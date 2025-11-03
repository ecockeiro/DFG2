#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  1 19:52:10 2025

@author: everson
"""

# Item 5 — Av(z) decrescente com a profundidade (máximo na superfície)
# Proposta: Av(z) = A0 + m * z, com z<=0, A0>0 e m>0 pequeno o suficiente para manter Av>0 até HB.
# Escolhas coerentes com a escala dos itens seguintes (valores em 10^-4 m²/s):
# A0 = 40e-4 m²/s (4e-3) na superfície; declive m = 0.32e-4 m²/s por metro.
# Então Av(z) = 4e-3 + (0.32e-4)*z  (z negativo => Av decai com a profundidade).
import numpy as np
import matplotlib.pyplot as plt

rho = 1027.0
lat = -25.0
Omega = 7.2921159e-5
f = 2 * Omega * np.sin(np.deg2rad(lat))
s = np.sign(f)
f_abs = abs(f)

tau0 = 0.1
dz = 0.2
HB = 100.0  # domínio profundo o suficiente

# Perfil proposto para o Item 5 (decrescente com a profundidade)
A0 = 40e-4         # m²/s (máximo em z=0)
m  = 0.32e-4       # m²/s por metro
def Av_item5(z):
    return A0 + m * z  # z<=0 -> Av <= A0; manter positividade ao longo do domínio

# Malha em z (negativa para o cálculo); profundidade positiva para os gráficos
z = np.arange(-HB, 0 + dz, dz)
depth = -z
N = len(z)

# Av nas interfaces
z_interfaces = (z[:-1] + z[1:]) / 2.0
A_half = Av_item5(z_interfaces)

# Conferência: manter Av>0 no domínio
Av_min = A_half.min()
Av_max = A_half.max()

# Montagem do sistema tridiagonal (forma geral)
A = np.zeros((N, N), dtype=complex)
S = np.zeros(N, dtype=complex)

# Fundo (Dirichlet)
A[0, 0] = 1.0
S[0] = 0.0

# Internos
for j in range(1, N-1):
    A_jm = A_half[j-1]
    A_jp = A_half[j]
    A[j, j-1] = -A_jm / dz**2
    A[j, j]   = (A_jm + A_jp) / dz**2 + 1j * s * f_abs
    A[j, j+1] = -A_jp / dz**2

# Superfície (fluxo)
A_top = A_half[-1]
A[-1, -2] = -A_top
A[-1, -1] =  A_top
S[-1] = (dz / rho) * tau0

# Resolver
V = np.linalg.solve(A, S)
u = V.real
v = V.imag

# Plots com profundidade positiva no eixo y (superfície = 0)
plt.figure()
plt.plot(u, depth, label='u (numérico)')
plt.xlabel('u [m/s]'); plt.ylabel('Profundidade [m]')
plt.title('5) u(z) com Av(z) decrescente')
plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item5_u.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(v, depth, label='v (numérico)')
plt.xlabel('v [m/s]'); plt.ylabel('Profundidade [m]')
plt.title('5) v(z) com Av(z) decrescente')
plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item5_v.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(u, v, label='Numérico')
plt.xlabel('u [m/s]'); plt.ylabel('v [m/s]')
plt.title('5) Hodógrafo (Av decrescente)')
plt.axis('equal'); plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item5_hodo.png', dpi=200); plt.close()
plt.show()

# Métricas
U0 = abs(V[-1])
theta0 = np.degrees(np.arctan2(v[-1], u[-1]))
Mx = np.trapz(u, z); My = np.trapz(v, z); Mmod = np.hypot(Mx, My)

summary = {
    'N': N,
    'HB[m]': HB,
    'Av_surface_interface[m2/s]': Av_item5(-dz/2),
    'Av_min_interface[m2/s]': Av_min,
    'Av_max_interface[m2/s]': Av_max,
    'U0[m/s]': U0,
    'theta0_surface[deg]': theta0,
    'M_num_x[m2/s]': Mx,
    'M_num_y[m2/s]': My,
    '|M_num|[m2/s]': Mmod
}

summary
