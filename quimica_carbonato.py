"""
Quimica do sistema carbonato  CO2(aq)/H2CO3* - HCO3- - CO3(2-)  com Na+ e Cl-.

Novidades em relacao ao projeto anterior (que fixava as constantes a 25 C e usava solucao ideal):
  * constantes de equilibrio K1, K2, Kw e Henry kH em funcao da temperatura;
  * opcao de coeficientes de atividade (equacao de Davies, valida ate I ~ 0,5 mol/L);
  * solver de especiacao unico (balanco de carga), usado por C1, M1 e pela recuperacao;
  * capacidade tamponante e alcalinidade.

TEMPERATURA - como as constantes sao obtidas
  pK1(T), pK2(T): correlacoes de Plummer & Busenberg (1982), Geochim. Cosmochim. Acta 46, 1011.
  pKw(T)        : log Kw = -4470,99/T + 6,0875 - 0,01706*T   (correlacao usual, 0-60 C).
  kH(T)         : van't Hoff, d ln kH / d(1/T) = 2400 K (valor recomendado por Sander para CO2).
  ATENCAO: os coeficientes foram digitados de memoria e conferidos numericamente contra valores
  tabelados de pK (0, 25 e 50 C) em teste_integrado.py; confira com a fonte antes de publicar.
  As correlacoes sao usadas apenas como DESLOCAMENTO em relacao a 25 C, ancorado nas constantes do
  projeto (pK1 = 6,35; pK2 = 10,33; pKw = 14,00; kH25 = 0,034). Assim, a 25 C o resultado e
  identico ao do codigo anterior.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

M_CO2 = 44.01         # g/mol
M_HCL = 36.461        # g/mol
M_NAOH = 39.997       # g/mol
PK1_25, PK2_25, PKW_25 = 6.35, 10.33, 14.00
KH25_PADRAO = 0.034   # mol/(L.atm)
DLNKH_DINVT = 2400.0  # K


# --------------------------------------------------------------------------- #
# Constantes em funcao de T
# --------------------------------------------------------------------------- #
def _pk1_pb(T):
    return -(-356.3094 - 0.06091964 * T + 21834.37 / T + 126.8339 * np.log10(T) - 1684915.0 / T ** 2)


def _pk2_pb(T):
    return -(-107.8871 - 0.03252849 * T + 5151.79 / T + 38.92561 * np.log10(T) - 563713.9 / T ** 2)


def _pkw_corr(T):
    return 4470.99 / T - 6.0875 + 0.01706 * T


def pK_T(T_C: float = 25.0):
    """(pK1, pK2, pKw) na temperatura T_C, ancorados em 25 C."""
    T, T0 = T_C + 273.15, 298.15
    return (PK1_25 + (_pk1_pb(T) - _pk1_pb(T0)),
            PK2_25 + (_pk2_pb(T) - _pk2_pb(T0)),
            PKW_25 + (_pkw_corr(T) - _pkw_corr(T0)))


def constantes(T_C: float = 25.0):
    """(K1, K2, Kw) termodinamicas (mol/L) a T_C."""
    pk1, pk2, pkw = pK_T(T_C)
    return 10.0 ** -pk1, 10.0 ** -pk2, 10.0 ** -pkw


def kH_T(T_C: float = 25.0, kH25: float = KH25_PADRAO) -> float:
    """Constante de Henry do CO2, [CO2(aq)] = kH * P_CO2, em mol/(L.atm)."""
    T = T_C + 273.15
    return float(kH25 * np.exp(DLNKH_DINVT * (1.0 / T - 1.0 / 298.15)))


# --------------------------------------------------------------------------- #
# Atividade (Davies)
# --------------------------------------------------------------------------- #
def A_debye(T_C: float) -> float:
    """Constante A de Debye-Huckel (log10, mol/L) a partir da permissividade da agua
    (Malmberg & Maryott): ~0,51 a 25 C."""
    eps = 87.740 - 0.40008 * T_C + 9.398e-4 * T_C ** 2 - 1.410e-6 * T_C ** 3
    return 1.8248e6 * (eps * (T_C + 273.15)) ** -1.5


def gamma_davies(z: int, I: float, T_C: float) -> float:
    s = np.sqrt(max(I, 0.0))
    return float(10.0 ** (-A_debye(T_C) * z * z * (s / (1.0 + s) - 0.3 * I)))


# --------------------------------------------------------------------------- #
# Especiacao
# --------------------------------------------------------------------------- #
def razoes(aH: float, T_C: float = 25.0, g1: float = 1.0, g2: float = 1.0):
    """([HCO3-]/[CO2], [CO3--]/[HCO3-]) para atividade de H+ = aH."""
    K1, K2, _ = constantes(T_C)
    return K1 / (aH * g1), K2 * g1 / (aH * g2)


def alfas_de_pH(pH, T_C: float = 25.0, I: float = 0.0, atividade: bool = False):
    """(alfa0, alfa1, alfa2); pH = -log10 aH. Com atividade usa gamma(I)."""
    aH = 10.0 ** (-np.asarray(pH, dtype=float))
    g1, g2 = (gamma_davies(1, I, T_C), gamma_davies(2, I, T_C)) if atividade else (1.0, 1.0)
    r1, r2 = razoes(aH, T_C, g1, g2)
    a0 = 1.0 / (1.0 + r1 + r1 * r2)
    return a0, r1 * a0, r1 * r2 * a0


def especiar(na: float, cl: float, ct: float, T_C: float = 25.0, atividade: bool = False) -> dict:
    """Especiacao no equilibrio. Entradas em mol/L: Na+, Cl-, CT (carbono inorganico total).
    Fecha o balanco de carga:  Na + [H+] = Cl + [OH-] + [HCO3-] + 2[CO3--].
    pH = -log10(aH) (o que um pH-metro le); com atividade=False coincide com -log10[H+]."""
    K1, K2, KW = constantes(T_C)
    I = 0.5 * (na + cl) if atividade else 0.0
    for _ in range(80):
        g1, g2 = (gamma_davies(1, I, T_C), gamma_davies(2, I, T_C)) if atividade else (1.0, 1.0)

        def f(s):
            h = 10.0 ** s
            r1, r2 = K1 / (h * g1), K2 * g1 / (h * g2)
            a0 = 1.0 / (1.0 + r1 + r1 * r2)
            return na + h / g1 - cl - KW / (h * g1) - ct * a0 * (r1 + 2.0 * r1 * r2)

        s = brentq(f, -15.5, 1.5, xtol=1e-14)
        h = 10.0 ** s
        r1, r2 = K1 / (h * g1), K2 * g1 / (h * g2)
        a0 = 1.0 / (1.0 + r1 + r1 * r2)
        a1, a2 = r1 * a0, r1 * r2 * a0
        H, OH = h / g1, KW / (h * g1)
        I_new = 0.5 * (na + cl + H + OH + ct * (a1 + 4.0 * a2))
        if not atividade or abs(I_new - I) < 1e-13:
            I = I_new
            break
        I = I_new
    return dict(pH=-s, pH_conc=-np.log10(H), H=H, OH=OH, a0=a0, a1=a1, a2=a2,
                CO2aq=a0 * ct, HCO3=a1 * ct, CO3=a2 * ct, I=I, g1=g1, g2=g2,
                alcalinidade=na - cl, ct=ct, na=na, cl=cl)


def na_de_pH_ct(pH: float, ct: float, T_C: float = 25.0, atividade: bool = False, cl: float = 0.0) -> float:
    """[Na+] (mol/L) que produz pH e CT dados (balanco de carga, resolvido iterativamente com I)."""
    K1, K2, KW = constantes(T_C)
    I = 0.0
    h = 10.0 ** (-pH)
    for _ in range(80):
        g1, g2 = (gamma_davies(1, I, T_C), gamma_davies(2, I, T_C)) if atividade else (1.0, 1.0)
        r1, r2 = K1 / (h * g1), K2 * g1 / (h * g2)
        a0 = 1.0 / (1.0 + r1 + r1 * r2)
        a1, a2 = r1 * a0, r1 * r2 * a0
        H, OH = h / g1, KW / (h * g1)
        na = cl + OH - H + ct * (a1 + 2.0 * a2)
        I_new = 0.5 * (na + cl + H + OH + ct * (a1 + 4.0 * a2)) if atividade else 0.0
        if not atividade or abs(I_new - I) < 1e-13:
            return float(na)
        I = I_new
    return float(na)


def pH_para_alfa0(alvo: float, T_C: float = 25.0, I: float = 0.0, atividade: bool = False) -> float:
    """pH (leitura do medidor) em que alfa0 = alvo, a T e (se atividade) a forca ionica I dadas."""
    f = lambda pH: alfas_de_pH(pH, T_C, I, atividade)[0] - alvo
    return float(brentq(f, -1.0, 14.0, xtol=1e-12))


def capacidade_tamponante(pH, ct: float, T_C: float = 25.0, I: float = 0.0, atividade: bool = False):
    """beta = dCb/dpH (mol/L por unidade de pH) = ln10 * ([H+]+[OH-]+CT*(a0a1+a1a2+4a0a2))."""
    pH = np.asarray(pH, dtype=float)
    _, _, KW = constantes(T_C)
    g1 = gamma_davies(1, I, T_C) if atividade else 1.0
    a0, a1, a2 = alfas_de_pH(pH, T_C, I, atividade)
    H, OH = 10.0 ** (-pH) / g1, KW / (10.0 ** (-pH) * g1)
    return np.log(10.0) * (H + OH + ct * (a0 * a1 + a1 * a2 + 4.0 * a0 * a2))
