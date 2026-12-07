"""
Modelo de contactor de membrana (fibra oca) para captura de CO2 em CONTRA-CORRENTE,
com fator de enriquecimento dependente do pH e pH determinado pela [NaOH].

CADEIA DE CAUSA E EFEITO (recalculada em cada ponto do contactor)
-----------------------------------------------------------------
    [NaOH] + carbono inorganico ja absorvido (CT)  --balanco de carga-->  pH
    pH                                             --tabela e(pH)------>  e
    KL = KL_fisico * e                                                    (KL local)
    J  = KL * (C* - C_CO2,liquido)                                        (fluxo)
    J consome OH-  ->  CT sobe  ->  pH cai  ->  e cai  ->  KL cai         (iteracao)

Como o liquido entra do lado oposto ao do gas, o problema e um BVP em dois pontos.
Resolvemos por "shooting" (brentq): chuta-se o CT em uma ponta, marcha-se o contactor
e ajusta-se o chute ate o CT na outra ponta bater com o CT de entrada do liquido.

DOIS ESQUEMAS NUMERICOS
-----------------------
 'celulas' (padrao)  Reproduz a planilha: celulas de dz (1 cm), gas por Euler explicito,
                     liquido entrando pelo lado oposto. A tabela e(pH) da planilha foi
                     calibrada com ESTE esquema -> usa-la com outro esquema e inconsistente.
 'rk4'               Solucao continua (independente de dz). Usa e(pH) e c_vs
                     RECALIBRADOS para reproduzir os mesmos dados experimentais.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Optional

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq

_trapz = getattr(np, "trapezoid", None) or np.trapz   # numpy 1.x e 2.x

# --------------------------------------------------------------------------- #
# Constantes e tabelas (da planilha)
# --------------------------------------------------------------------------- #
from quimica_carbonato import constantes as _constantes_T   # K1, K2, Kw em funcao de T

K1 = 10 ** -6.35          # H2CO3* <-> HCO3-   (25 C)   [padrao; a T != 25 C usa _constantes_T]
K2 = 10 ** -10.33         # HCO3-  <-> CO3--   (25 C)
KW = 1.0e-14              # produto ionico da agua (25 C)
KC25 = (K1, K2, KW)
DLNKH_DINVT = 2400.0      # K - van't Hoff do CO2 em agua (Sander)
M_CO2 = 44.01             # g/mol

TAB_PH = np.array([5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 8.5, 9.0, 9.5,
                   10.0, 10.5, 11.0, 11.5, 12.0, 12.5, 13.0])
TAB_E_PLANILHA = np.array([1.0, 2.056482, 3.134860, 4.262504, 5.433940, 6.660116,
                           7.930085, 9.309533, 10.754669, 12.331181, 14.071913,
                           15.998761, 18.188361, 20.815882, 24.056490, 28.435690,
                           35.617579])
C_VS_PLANILHA = 0.0376446801448799      # fator de correcao da Leveque (planilha V3)

TAB_T = np.array([0, 5, 10, 20, 25, 30, 40, 50, 60, 80, 100], dtype=float)
TAB_MU = np.array([1.792, 1.519, 1.307, 1.002, 0.89, 0.797, 0.653, 0.547,
                   0.466, 0.355, 0.282])                      # mPa.s


def y_saida_experimental_pct(pH):
    """Ajuste experimental da planilha: y_CO2 de saida (%) em funcao do pH."""
    return -2.5966 * np.asarray(pH, dtype=float) + 35.039


_PH_GRID = np.linspace(TAB_PH[0], TAB_PH[-1], 2001)


def _tabela_e(chave: str) -> np.ndarray:
    return TAB_E_PLANILHA if chave == "planilha" else calibrar("rk4")["tab_e"]


@lru_cache(maxsize=4)
def _e_grid(chave: str):
    """e(pH) numa grade fina (PCHIP monotona) -> np.interp rapido na integracao."""
    return PchipInterpolator(TAB_PH, _tabela_e(chave))(_PH_GRID)


def fator_enriquecimento(pH, tabela: str = "planilha"):
    """e(pH). pH<5 -> e=1 (absorcao fisica). pH>13 trava em e(13): fora da faixa
    calibrada nao extrapolamos."""
    return np.interp(np.clip(pH, TAB_PH[0], TAB_PH[-1]), _PH_GRID, _e_grid(tabela))


# --------------------------------------------------------------------------- #
# Propriedades dependentes de T
# --------------------------------------------------------------------------- #
def kH_T(T_C: float, kH25: float = 0.034) -> float:
    """Henry do CO2 (mol/(L.atm)) corrigida para T (van't Hoff)."""
    T = T_C + 273.15
    return float(kH25 * np.exp(DLNKH_DINVT * (1.0 / T - 1.0 / 298.15)))


def D_T(T_C: float, D25: float = 1.9e-9) -> float:
    """D(T) = D25 * (T/298,15) * mu25/mu(T)   (igual a planilha, colunas O:R)."""
    mu = np.interp(T_C, TAB_T, TAB_MU)
    mu25 = np.interp(25.0, TAB_T, TAB_MU)
    return float(D25 * ((T_C + 273.15) / 298.15) * (mu25 / mu))


# --------------------------------------------------------------------------- #
# Quimica do carbonato:  pH = f([Na+], CT)
# --------------------------------------------------------------------------- #
def _alphas(H, kc=KC25):
    k1, k2, _ = kc
    den = H * H + k1 * H + k1 * k2
    return H * H / den, k1 * H / den, k1 * k2 / den


def _carga(H, na, ct, kc=KC25):
    """Balanco de carga: [Na+]+[H+]-[OH-]-[HCO3-]-2[CO3--] (mol/L). Crescente em H."""
    _, a1, a2 = _alphas(H, kc)
    return na + H - kc[2] / H - ct * (a1 + 2.0 * a2)


def pH_equilibrio(na_M, ct_M, kc=KC25):
    """pH que fecha o balanco de carga (bissecao vetorizada em log10[H+])."""
    na_M = np.asarray(na_M, dtype=float)
    ct_M = np.asarray(ct_M, dtype=float)
    shape = np.broadcast(na_M, ct_M).shape
    na_b, ct_b = np.broadcast_to(na_M, shape), np.broadcast_to(ct_M, shape)
    lo = np.full(shape, -15.5)       # H baixo  -> residuo < 0
    hi = np.full(shape, -1.5)        # H alto   -> residuo > 0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        pos = _carga(10.0 ** mid, na_b, ct_b, kc) > 0
        hi = np.where(pos, mid, hi)
        lo = np.where(pos, lo, mid)
    return -0.5 * (lo + hi)


def alfa0(pH, kc=KC25):
    """Fracao de CO2(aq) livre no carbono inorganico total."""
    return _alphas(10.0 ** (-np.asarray(pH, dtype=float)), kc)[0]


def tabela_pH_vs_CT(na_M: float, ct_max_M: float, n: int = 500, kc=KC25):
    """pH(CT) para um [Na+] fixo -> interpolacao rapida durante a integracao."""
    ct = np.unique(np.concatenate([[0.0],
                                   np.logspace(-10, np.log10(max(ct_max_M, 1e-9)), n),
                                   np.linspace(0.0, ct_max_M, n)]))
    return ct, pH_equilibrio(na_M, ct, kc)


def pH_inicial_naoh(naoh_M: float) -> float:
    """pH da solucao de NaOH fresca (antes de absorver CO2)."""
    return float(pH_equilibrio(naoh_M, 0.0))


def naoh_para_pH(pH_alvo: float) -> float:
    """[NaOH] (mol/L) que produz um dado pH inicial: [OH-] = 10^(pH-14)."""
    return float(10.0 ** (pH_alvo - 14.0))


# --------------------------------------------------------------------------- #
# Parametros
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    # gas
    y_in: float = 0.2331               # fracao molar de CO2 na entrada (-)
    P_atm: float = 1.0                 # pressao total (atm)
    T_C: float = 25.0                  # temperatura (C)
    G_in: float = 6.5e-5               # vazao molar total de gas na entrada (mol/s)
    # liquido
    Ql_Lh: float = 280.0               # vazao de liquido (L/h)
    naoh_M: float = 0.1                # [NaOH] (mol/L)  -> define o pH
    pH_fixo: Optional[float] = None    # se != None ignora a NaOH e fixa o pH (modo planilha)
    CT_in_molm3: float = 0.0           # carbono inorganico dissolvido na entrada (mol/m3)
    # geometria
    N_fib: int = 118
    d: float = 1.0e-3                  # diametro da fibra (m)
    L: float = 0.27                    # comprimento (m)
    # propriedades / calibracao
    kH25: float = 0.034                # mol/(L.atm)
    D25: float = 1.9e-9                # m2/s
    c_vs: Optional[float] = None       # None -> valor calibrado do esquema escolhido
    e_fixo: Optional[float] = None     # forca e constante (usado na calibracao)
    # numerica
    esquema: str = "celulas"           # 'celulas' (planilha) | 'rk4' (continuo)
    dz: float = 0.01                   # passo (m)
    contrapressao: str = "auto"        # 'auto' | 'livre' | 'total'
    pH_ref: str = "local"              # 'local' (pH cai ao longo do modulo) | 'entrada' (e fixo pelo pH de entrada)

    # --- derivados
    @property
    def Ql(self) -> float:             # m3/s
        return self.Ql_Lh / 3.6e6

    @property
    def A_st(self) -> float:           # secao transversal dos lumens (m2)
        return self.N_fib * np.pi * (self.d / 2.0) ** 2

    @property
    def Vs(self) -> float:             # velocidade do liquido no lumen (m/s)
        return self.Ql / self.A_st

    @property
    def perim_total(self) -> float:    # area de troca por metro de modulo (m2/m)
        return self.N_fib * np.pi * self.d

    @property
    def tabela_e(self) -> str:
        return "planilha" if self.esquema == "celulas" else "rk4"

    @property
    def usa_co2_livre(self) -> bool:
        if self.contrapressao == "auto":
            return self.pH_fixo is None
        return self.contrapressao == "livre"


def kl_leveque(D, Vs, d, L):
    """Leveque (laminar): KL = 1,615 * D * (Vs/(D*d*L))^(1/3)."""
    return 1.615 * D * (Vs / (D * d * L)) ** (1.0 / 3.0)


def c_vs_padrao(esquema: str) -> float:
    return C_VS_PLANILHA if esquema == "celulas" else calibrar("rk4")["c_vs"]


def kl_fisico(p: Params) -> float:
    """KL fisico (e = 1) = c_vs * Leveque(D(T), Vs, d, L)."""
    c = p.c_vs if p.c_vs is not None else c_vs_padrao(p.esquema)
    return c * kl_leveque(D_T(p.T_C, p.D25), p.Vs, p.d, p.L)


# --------------------------------------------------------------------------- #
# Fisica local (compartilhada pelos dois esquemas)
# --------------------------------------------------------------------------- #
def _contexto(p: Params) -> dict:
    na = 0.0 if p.pH_fixo is not None else p.naoh_M
    ct_max_molm3 = max(p.y_in * p.G_in / p.Ql + p.CT_in_molm3, 1e-6) * 1.1
    kc = _constantes_T(p.T_C)
    ph_ct, ph_tab = tabela_pH_vs_CT(na, ct_max_molm3 / 1000.0, kc=kc)
    pH_in = float(np.interp(p.CT_in_molm3 / 1000.0, ph_ct, ph_tab))
    return dict(kl_f=kl_fisico(p), kH=kH_T(p.T_C, p.kH25), ph_ct=ph_ct, ph_tab=ph_tab,
                ct_max=ct_max_molm3, livre=p.usa_co2_livre, tab=p.tabela_e, pH_in=pH_in, kc=kc)


def _local(y, CT, p: Params, ctx: dict):
    """Estado local: (C*, pH, e, KL, C_liquido_efetivo) dado y (gas) e CT (liquido, mol/m3)."""
    Cstar = ctx["kH"] * y * p.P_atm * 1000.0
    pH = p.pH_fixo if p.pH_fixo is not None else float(np.interp(CT / 1000.0, ctx["ph_ct"], ctx["ph_tab"]))
    pH_e = ctx["pH_in"] if (p.pH_ref == "entrada" and p.pH_fixo is None) else pH
    e = p.e_fixo if p.e_fixo is not None else float(fator_enriquecimento(pH_e, ctx["tab"]))
    C_liq = float(alfa0(pH, ctx["kc"])) * CT if ctx["livre"] else CT
    return Cstar, pH, e, ctx["kl_f"] * e, C_liq


def _q_lin(y, CT, p, ctx):
    """Taxa de transferencia por metro de modulo (mol/(s.m))."""
    Cstar, pH, e, KL, C_liq = _local(y, CT, p, ctx)
    return KL * (Cstar - C_liq) * p.perim_total


# ---- esquema 'celulas' (igual a planilha) --------------------------------- #
def _liquido_proxima_celula(C: float, y2: float, p: Params, ctx: dict, dz: float, Ql: float) -> float:
    """Resolve C' = C - Q(y2, C')*dz/Ql (liquido que entra na proxima celula; implicito).
    Ponto fixo (rapido, contrativo no caso comum); se nao convergir -- p.ex. NaOH baixa, onde
    o pH colapsa perto da entrada do liquido -- cai para brentq com bracket."""
    qd0 = _q_lin(y2, C, p, ctx) * dz / Ql
    x = C - qd0
    for _ in range(8):
        x_new = C - _q_lin(y2, x, p, ctx) * dz / Ql
        if abs(x_new - x) <= 1e-13 * (1.0 + abs(x)):
            return x_new
        x = x_new
    g = lambda v: v + _q_lin(y2, v, p, ctx) * dz / Ql - C
    if qd0 == 0.0:
        return C
    sgn = 1.0 if qd0 > 0 else -1.0
    w = 2.0 * abs(qd0)
    for _ in range(80):
        a = C - sgn * w
        if g(a) * qd0 <= 0.0:
            lo, hi = (a, C) if sgn > 0 else (C, a)
            return brentq(g, lo, hi, xtol=1e-15, rtol=1e-13, maxiter=200)
        w *= 2.0
    return x          # nao deveria ocorrer


def _marchar_celulas(u: float, p: Params, ctx: dict, guardar: bool = False):
    M = max(int(round(p.L / p.dz)), 1)
    dz = p.L / M
    Ql = p.Ql
    y, G = p.y_in, p.G_in
    C = u                                    # CT do liquido que ENTRA na celula 1 (lado z+)
    Cs, ys, Gs, Qs = [], [], [], []
    for n in range(M):
        Q = min(_q_lin(y, C, p, ctx) * dz, y * G)      # nao remove mais CO2 do que ha no gas
        G2 = G - Q
        y2 = (y * G - Q) / G2 if G2 > 0 else 0.0
        Cs.append(C); ys.append(y); Gs.append(G); Qs.append(Q)
        if n < M - 1:                         # liquido que entra na proxima celula (implicito)
            C = _liquido_proxima_celula(C, y2, p, ctx, dz, Ql)
        y, G = y2, G2
    resid = C - p.CT_in_molm3
    if not guardar:
        return resid
    return resid, dict(C=np.array(Cs), y_ent=np.array(ys), G_ent=np.array(Gs),
                       Q=np.array(Qs), y_out=y, G_out=G, dz=dz, M=M)


# ---- esquema 'rk4' (continuo) --------------------------------------------- #
def _marchar_rk4(ct0: float, p: Params, ctx: dict, guardar: bool = False):
    M = max(int(round(p.L / p.dz)), 1)
    h = p.L / M
    Ql = p.Ql

    def f(N, G, CT):
        q = _q_lin(N / G, CT, p, ctx)
        return -q, -q, -q / Ql

    N, G, CT = p.y_in * p.G_in, p.G_in, ct0
    Ns, Gs, CTs = [N], [G], [CT]
    for _ in range(M):
        k1 = f(N, G, CT)
        k2 = f(N + .5 * h * k1[0], G + .5 * h * k1[1], CT + .5 * h * k1[2])
        k3 = f(N + .5 * h * k2[0], G + .5 * h * k2[1], CT + .5 * h * k2[2])
        k4 = f(N + h * k3[0], G + h * k3[1], CT + h * k3[2])
        N += h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        G += h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        CT += h / 6 * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        Ns.append(N); Gs.append(G); CTs.append(CT)
    resid = CT - p.CT_in_molm3
    if not guardar:
        return resid
    return resid, dict(N=np.array(Ns), G=np.array(Gs), CT=np.array(CTs), M=M, dz=h)


# --------------------------------------------------------------------------- #
# Solucao do BVP e pos-processamento
# --------------------------------------------------------------------------- #
def simular(p: Params) -> dict:
    """Resolve o contactor em contra-corrente e devolve perfis + indicadores."""
    if p.esquema not in ("celulas", "rk4"):
        raise ValueError("esquema deve ser 'celulas' ou 'rk4'")
    ctx = _contexto(p)
    marchar = _marchar_celulas if p.esquema == "celulas" else _marchar_rk4
    lo, hi = p.CT_in_molm3, ctx["ct_max"]
    f = lambda x: marchar(x, p, ctx)
    r_lo, r_hi = f(lo), f(hi)
    if r_lo * r_hi > 0:
        raise RuntimeError("Nao foi possivel fechar o balanco em contra-corrente "
                           "(verifique vazoes/parametros).")
    u = brentq(f, lo, hi, xtol=1e-13, rtol=1e-12, maxiter=300)
    resid, raw = marchar(u, p, ctx, guardar=True)

    N0 = p.y_in * p.G_in
    if p.esquema == "celulas":
        M, dz = raw["M"], raw["dz"]
        z = np.arange(M + 1) * dz
        y = np.append(raw["y_ent"], raw["y_out"])                      # gas no no k (entra na celula k+1)
        G = np.append(raw["G_ent"], raw["G_out"])
        ct_saida = u + raw["Q"][0] / p.Ql                              # no 0 = saida real do liquido
        CT = np.concatenate([[ct_saida], raw["C"]])                    # no k = liquido que entra na celula k
        N_out, G_out, y_out = raw["y_out"] * raw["G_out"], raw["G_out"], raw["y_out"]
    else:
        z = np.linspace(0, p.L, raw["M"] + 1)
        N, G, CT = raw["N"], raw["G"], raw["CT"]
        y = N / G
        ct_saida = u
        N_out, G_out = N[-1], G[-1]
        y_out = N_out / G_out

    pH = np.empty_like(z); e = np.empty_like(z); KL = np.empty_like(z)
    flux = np.empty_like(z); Cstar = np.empty_like(z); Cliq = np.empty_like(z)
    for k in range(len(z)):
        Cstar[k], pH[k], e[k], KL[k], Cliq[k] = _local(y[k], CT[k], p, ctx)
        flux[k] = KL[k] * (Cstar[k] - Cliq[k])

    removido = N0 - N_out
    res = dict(
        z=z, y=y, G=G, CT=CT, pH=pH, e=e, KL=KL, flux=flux, Cstar=Cstar, C_liq=Cliq,
        kl_fisico=ctx["kl_f"], kH=ctx["kH"], Vs=p.Vs, Re=997.0 * p.Vs * p.d / 8.9e-4,
        y_out=float(y_out), G_out=float(G_out), N_out=float(N_out),
        remocao_pct=float(removido / N0 * 100.0) if N0 > 0 else 0.0,
        removido_mols=float(removido),
        removido_mg_h=float(removido * M_CO2 * 1000.0 * 3600.0),
        CT_saida_liquido=float(ct_saida), CT_in=float(p.CT_in_molm3),
        balanco_liquido_erro=float(p.Ql * (ct_saida - p.CT_in_molm3) - removido),
        pH_entrada_liquido=float(pH[-1]), pH_saida_liquido=float(pH[0]),
        e_entrada=float(e[-1]), e_saida=float(e[0]),
        e_medio=float(_trapz(e, z) / p.L), KL_medio=float(_trapz(KL, z) / p.L),
        naoh_consumido_pct=None, esquema=p.esquema,
    )
    if p.pH_fixo is None and p.naoh_M > 0:
        # cada CO2 consome ate 2 OH- (CO2 + 2OH- -> CO3-- + H2O)
        res["naoh_consumido_pct"] = float(min(100.0, 2.0 * (ct_saida - p.CT_in_molm3) / 1000.0 / p.naoh_M * 100.0))
    return res


# --------------------------------------------------------------------------- #
# Calibracao: acha c_vs e e(pH) que reproduzem y_saida experimental (planilha)
# --------------------------------------------------------------------------- #
@lru_cache(maxsize=4)
def calibrar(esquema: str = "rk4") -> dict:
    """Recalibra KL(pH) para um esquema numerico, nas condicoes experimentais base
    (Params() padrao), de modo que y_saida(pH) = -2,5966*pH + 35,039 (%)."""
    base = Params(esquema=esquema, c_vs=1.0)       # c_vs=1 -> KL_fisico = Leveque puro
    kl_lev = kl_fisico(base)
    kl_pH = []
    for pH in TAB_PH:
        alvo = y_saida_experimental_pct(pH) / 100.0

        def resid(kl):
            return simular(replace(base, pH_fixo=float(pH), e_fixo=kl / kl_lev))["y_out"] - alvo

        kl_pH.append(brentq(resid, 1e-8, 1e-3, xtol=1e-14, rtol=1e-10))
    kl_pH = np.array(kl_pH)
    return dict(c_vs=float(kl_pH[0] / kl_lev), tab_e=kl_pH / kl_pH[0], kl_pH=kl_pH)


def varrer_naoh(p: Params, naoh_lista) -> list[dict]:
    """Remocao e pH para uma lista de [NaOH] (mol/L)."""
    saida = []
    for c in naoh_lista:
        r = simular(replace(p, naoh_M=float(c), pH_fixo=None))
        saida.append(dict(naoh_M=float(c), pH_in=r["pH_entrada_liquido"], pH_out=r["pH_saida_liquido"],
                          e_medio=r["e_medio"], KL_medio=r["KL_medio"], remocao_pct=r["remocao_pct"],
                          y_out=r["y_out"], naoh_consumido_pct=r["naoh_consumido_pct"]))
    return saida
