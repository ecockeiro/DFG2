#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Nov  1 19:41:38 2025

@author: everson
"""

# Reexecutar Item 4 com uma profundidade de repouso mais robusta (HB fixo), 
# pois Av(-dz/2) ~ 3.2e-6 m²/s dá HE_eff muito pequena e um domínio raso demais.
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

def Av_madsen(z):
    return (-0.32 * z) * 1e-4  # m²/s, z<0

# Vamos usar um HB fixo, suficientemente profundo para amortecer a solução (p.ex. 100 m)
HB = 100.0

z = np.arange(-HB, 0 + dz, dz)
N = len(z)

# Av nas interfaces
z_interfaces = (z[:-1] + z[1:]) / 2.0
A_half = Av_madsen(z_interfaces)

# Montar sistema tridiagonal
A = np.zeros((N, N), dtype=complex)
S = np.zeros(N, dtype=complex)

# Fundo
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

# Plots
plt.figure()
plt.plot(u, z, label='u (numérico)')
plt.xlabel('u [m/s]'); plt.ylabel('z [m]')
plt.title('4) u(z) com Av(z) linear (Madsen)')
plt.gca(); plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item4_u_HB100.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(v, z, label='v (numérico)')
plt.xlabel('v [m/s]'); plt.ylabel('z [m]')
plt.title('4) v(z) com Av(z) linear (Madsen)')
plt.gca(); plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item4_v_HB100.png', dpi=200); plt.close()
plt.show()

plt.figure()
plt.plot(u, v, label='Numérico')
plt.xlabel('u [m/s]'); plt.ylabel('v [m/s]')
plt.title('4) Hodógrafo (Av linear)')
plt.axis('equal'); plt.legend(); plt.tight_layout()
# plt.savefig('/mnt/data/item4_hodo_HB100.png', dpi=200); plt.close()
plt.show()

U0 = abs(V[-1])
theta0 = np.degrees(np.arctan2(v[-1], u[-1]))
Mx = np.trapz(u, z); My = np.trapz(v, z); Mmod = np.hypot(Mx, My)

summary = {
    'N': N,
    'HB[m]': HB,
    'Av_surface_interface[m2/s]': Av_madsen(-dz/2),
    'U0[m/s]': U0,
    'theta0_surface[deg]': theta0,
    'M_num_x[m2/s]': Mx,
    'M_num_y[m2/s]': My,
    '|M_num|[m2/s]': Mmod
}

summary
