#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  1 20:06:40 2025

@author: everson
"""

# Correção da interpolação: np.interp exige x crescente. Vamos ordenar z_tab_signed em ordem crescente.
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
HB = 200.0

z_tab = np.array([0, 10, 15, 27, 35, 50, 58, 65, 78, 85, 100, 150, 200], dtype=float)
Av_tab_1e4 = np.array([40, 25, 21, 27, 40, 41, 45, 32, 13, 5, 2.5, 1.8, 1.0], dtype=float)
z_tab_signed = -z_tab
Av_tab = Av_tab_1e4 * 1e-4

# Ordenar por z crescente (mais negativo -> zero)
idx = np.argsort(z_tab_signed)
z_tab_ord = z_tab_signed[idx]
Av_tab_ord = Av_tab[idx]

z = np.arange(-HB, 0 + dz, dz)
depth = -z
z_interfaces = (z[:-1] + z[1:]) / 2.0

Av_interfaces = np.interp(z_interfaces, z_tab_ord, Av_tab_ord, left=Av_tab_ord[0], right=Av_tab_ord[-1])

# Verificar faixa
Av_interfaces_min = Av_interfaces.min()
Av_interfaces_max = Av_interfaces.max()

# Montagem e solução
N = len(z)
A = np.zeros((N, N), dtype=complex)
S = np.zeros(N, dtype=complex)

A[0, 0] = 1.0
for j in range(1, N-1):
    A_jm = Av_interfaces[j-1]
    A_jp = Av_interfaces[j]
    A[j, j-1] = -A_jm / dz**2
    A[j, j]   = (A_jm + A_jp) / dz**2 + 1j * s * f_abs
    A[j, j+1] = -A_jp / dz**2

A_top = Av_interfaces[-1]
A[-1, -2] = -A_top
A[-1, -1] =  A_top
S[-1] = (dz / rho) * tau0

V = np.linalg.solve(A, S)
u = V.real
v = V.imag

# Plots atualizados
plt.figure()
plt.plot(u, depth, label='u (numérico)')
plt.xlabel('u [m/s]'); plt.ylabel('Profundidade [m]')
plt.title('8) — u(z) com Av(z) KPP (tabelado)')
plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item8_u_corr.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(v, depth, label='v (numérico)')
plt.xlabel('v [m/s]'); plt.ylabel('Profundidade [m]')
plt.title('8) v(z) com Av(z) KPP (tabelado)')
plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item8_v_corr.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(u, v, label='Numérico')
plt.xlabel('u [m/s]'); plt.ylabel('v [m/s]')
plt.title('8) Hodógrafo (Av KPP)')
plt.axis('equal'); plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item8_hodo_corr.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(Av_interfaces, -z_interfaces)
plt.xlabel(r'$A_v$ [m$^2$/s]'); plt.ylabel('Profundidade [m]')
plt.title('8) — Perfil $A_v(z)$ interpolado (interfaces)')
plt.tight_layout()
# plt.savefig('/mnt/data/item8_Av_profile_corr.png', dpi=200); plt.close()
plt.show()

U0 = abs(V[-1])
theta0 = np.degrees(np.arctan2(v[-1], u[-1]))
Mx = np.trapz(u, z)
My = np.trapz(v, z)
Mmod = np.hypot(Mx, My)

summary = {
    'N': N,
    'HB[m]': HB,
    'Av_surface_interface[m2/s]': Av_interfaces[-1],
    'Av_min_interface[m2/s]': Av_interfaces_min,
    'Av_max_interface[m2/s]': Av_interfaces_max,
    'U0[m/s]': U0,
    'theta0_surface[deg]': theta0,
    'M_num_x[m2/s]': Mx,
    'M_num_y[m2/s]': My,
    '|M_num|[m2/s]': Mmod
}

summary
