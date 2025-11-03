#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 11:11:44 2025

@author: everson
"""
import numpy as np
import matplotlib.pyplot as plt

# -----------------------------
# PARÂMETROS FÍSICOS
# -----------------------------
g = 9.81           # gravidade (m/s²)
H = 1500.0         # profundidade média (m)
f0 = -2 * 2 * np.pi / 86400 * np.sin(np.deg2rad(20))  # Coriolis em 20°S
s = 2e-3           # inclinação do fundo (adimensional)
A0 = 1.0           # amplitude (m²/s)
l = 2 * np.pi / (150e3)  # número de onda ao longo da costa (1/m)

# -----------------------------
# PARÂMETROS DERIVADOS
# -----------------------------
term = (f0 / np.sqrt(g * H)) ** 2
omega = - (f0 * s / H) * l / (l**2 + term)

# -----------------------------
# GRADE ESPACIAL E TEMPORAL
# -----------------------------
y = np.linspace(0, 300e3, 500)  # distância ao longo da costa (m)
t = 0                           # tempo (s) — pode mudar para ver a propagação

# -----------------------------
# CAMPOS ANALÍTICOS
# -----------------------------
arg = l * (y + (f0 * s * t / H) / (l**2 + term))
psi = A0 * np.cos(arg)
eta = (f0 / g) * psi
u = l * A0 * np.sin(arg)
v = np.zeros_like(u)

# -----------------------------
# GRÁFICOS
# -----------------------------
plt.figure(figsize=(7,4))
plt.plot(y / 1000, psi, label=r'$\psi$ (m$^2$/s)')
plt.plot(y / 1000, eta * 100, label=r'$\eta \times 100$ (m)')
plt.plot(y / 1000, u, label=r'$u$ (m/s)')
plt.xlabel('y (km)')
plt.title('8) $\psi$ superposta a topografia')
plt.legend()
plt.grid(True, ls=':')
plt.tight_layout()
plt.show()

print(f"Frequência angular ω = {omega:.3e} rad/s")
print(f"Período T = {2*np.pi/abs(omega)/86400:.2f} dias")
