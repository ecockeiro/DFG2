#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Nov  2 11:05:58 2025

@author: everson
"""

import numpy as np
import matplotlib.pyplot as plt

# ---------- Parâmetros físicos (escolhas típicas para margem leste do Brasil) ----------
f0 = -2*2*np.pi/86400 * np.sin(np.deg2rad(20))  # Coriolis (~20°S), negativo no HS
H = 1500.0                                      # profundidade média (m)
Rd = 25e3                                       # raio de deformação barotrópico efetivo (m) ~ ordem de 10-50 km
s = 2e-3                                        # inclinação média da isóbata (adimensional), ~ 1-3 x 10^-3
beta_T = f0*s/H                                 # "beta" topográfico (s^-1 m^-1)

# ---------- Questão 5: Diagrama de dispersão adimensional ----------
# Relação ω = beta_T * l / (l^2 + 1/Rd^2)
# Normalizações: kappa = l*Rd,  Omega = ω/(beta_T*Rd^2) = kappa/(kappa^2 + 1)
kappa = np.linspace(-6, 6, 400)
Omega = kappa/(kappa**2 + 1.0)

plt.figure(figsize=(6,4))
plt.plot(kappa, Omega, lw=2)
plt.axhline(0, lw=0.8)
plt.axvline(0, lw=0.8)
plt.xlabel(r'$y$-número de onda normalizado: $\ \kappa = l R_{de}$')
plt.ylabel(r'Frequência normalizada: $\ \Omega = \omega/(\beta_T R_{de}^2)$')
plt.title('5) Diagrama de Dispersão (adimensional)')
plt.grid(True, ls=':')
plt.tight_layout()
plt.show()

