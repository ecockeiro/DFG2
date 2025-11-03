#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  1 19:58:43 2025

@author: everson
"""

# Correção: o perfil gaussiano deve ter expoente NEGATIVO para decair fora de z=zl.
# Av(z) = (2.5 + 40 * exp( - (z - zl)^2 / l^2 )) * 1e-4 m²/s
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
HB = 100.0

zl = -15.0
l  = 12.0

def Av_item7_corr(z, zl=zl, l=l):
    return (2.5 + 40 * np.exp(-((z - zl) / l)**2)) * 1e-4  # m²/s

z = np.arange(-HB, 0 + dz, dz)
depth = -z
N = len(z)

z_interfaces = (z[:-1] + z[1:]) / 2.0
A_half = Av_item7_corr(z_interfaces, zl=zl, l=l)

A = np.zeros((N, N), dtype=complex)
S = np.zeros(N, dtype=complex)

A[0, 0] = 1.0
for j in range(1, N-1):
    A_jm = A_half[j-1]
    A_jp = A_half[j]
    A[j, j-1] = -A_jm / dz**2
    A[j, j]   = (A_jm + A_jp) / dz**2 + 1j * s * f_abs
    A[j, j+1] = -A_jp / dz**2

A_top = A_half[-1]
A[-1, -2] = -A_top
A[-1, -1] =  A_top
S[-1] = (dz / rho) * tau0

V = np.linalg.solve(A, S)
u = V.real
v = V.imag

plt.figure()
plt.plot(u, depth, label='u (numérico)')
plt.xlabel('u [m/s]'); plt.ylabel('Profundidade [m]')
plt.title('7) u(z) com Av(z) gaussiano')
plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item7_u_corr.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(v, depth, label='v (numérico)')
plt.xlabel('v [m/s]'); plt.ylabel('Profundidade [m]')
plt.title('7) v(z) com Av(z) gaussiano')
plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item7_v_corr.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(u, v, label='Numérico')
plt.xlabel('u [m/s]'); plt.ylabel('v [m/s]')
plt.title('7) Hodógrafo (Av gaussiano)')
plt.axis('equal'); plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item7_hodo_corr.png', dpi=200); plt.close()
plt.show()

U0 = abs(V[-1])
theta0 = np.degrees(np.arctan2(v[-1], u[-1]))
Mx = np.trapz(u, z); My = np.trapz(v, z); Mmod = np.hypot(Mx, My)

summary = {
    'HB[m]': HB,
    'zl[m]': zl,
    'l[m]': l,
    'Av_surface_interface[m2/s]': Av_item7_corr(-dz/2, zl=zl, l=l),
    'Av_min_interface[m2/s]': A_half.min(),
    'Av_max_interface[m2/s]': A_half.max(),
    'U0[m/s]': U0,
    'theta0_surface[deg]': theta0,
    'M_num_x[m2/s]': Mx,
    'M_num_y[m2/s]': My,
    '|M_num|[m2/s]': Mmod
}

summary
