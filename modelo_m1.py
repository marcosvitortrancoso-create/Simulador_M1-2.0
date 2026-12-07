"""
M1 (acidificacao) e recuperacao de CO2 - modelo evoluido.

Fluxograma:  C1 --(5)--> M1 <--(6: HCl do ED)--  ;  M1 --(7)--> C2

O QUE MUDOU EM RELACAO A VERSAO ANTERIOR (compatibilidade preservada: assinaturas e chaves antigas
continuam funcionando e, com T=25 C e atividade=False, os numeros sao os mesmos)
  1. Constantes K1, K2, Kw e kH dependem de T (quimica_carbonato.py).
  2. Opcao `atividade=True`: coeficientes de atividade de Davies (pH = -log10 aH, como no pH-metro).
  3. A demanda de HCl nao usa mais a forma fechada: resolve-se o balanco de carga COMPLETO da corrente 7
     (diluicao pelo volume da corrente 6 incluida) e acha-se, por raiz (brentq), o MENOR n_HCl com
     alfa0 >= alvo. A forma fechada ideal fica como verificacao (teste_integrado.py).
  4. Recuperacao em dois modelos, explicitamente distintos:
       (a) 'reservatorio' : equilibrio com gas de composicao fixa (reservatorio infinito);
       (b) 'gas finito'   : balanco de CO2 nas DUAS fases (vazao de gas definida; y de saida resultante).
     Em ambos ha re-especiacao do carbono remanescente com Na+ e Cl- conservados.
  5. Verificacoes de conservacao (C, Na, Cl, carga, soma de alfas, Henry, C entre fases).

HIPOTESES (explicitas)
  * M1 e misturador fechado e isotermico; reacoes acido-base instantaneas; volumes aditivos.
  * Unicos ions fortes: Na+ (da NaOH) e Cl- (do HCl).  Vazao volumetrica de 5 = vazao do liquido em C1.
  * CO2(aq) tratado como soluto neutro de atividade = concentracao (sem efeito Setschenow).
  * EQUILIBRIO != RECUPERACAO EFETIVA: os resultados de recuperacao sao LIMITES TERMODINAMICOS.
    A recuperacao efetiva depende da transferencia de massa em C2 (nao modelada aqui).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from modelo_contactor import Params, simular
from quimica_carbonato import (M_CO2, M_HCL, M_NAOH, alfas_de_pH, capacidade_tamponante, especiar,
                               kH_T, na_de_pH_ct, pH_para_alfa0 as _pH_alfa0)

Y_AR = 420e-6          # CO2 no ar ambiente (fracao molar)
GAS_PADRAO = {"Ar atmosférico (420 ppm)": Y_AR, "Baixo CO₂ (1%)": 0.01,
              "CO₂ intermediário (10%)": 0.10, "CO₂ puro (100%)": 1.0}


def naoh_para_pH(pH_alvo: float) -> float:
    """[NaOH] (mol/L) que produz um dado pH (ideal): [OH-] = 10^(pH-14)."""
    return float(10.0 ** (pH_alvo - 14.0))


# --------------------------------------------------------------------------- #
# Auxiliares compativeis com a versao anterior
# --------------------------------------------------------------------------- #
def alfas_pH(pH, T_C: float = 25.0):
    return alfas_de_pH(pH, T_C)


def pH_para_alfa0(alvo: float, T_C: float = 25.0, atividade: bool = False, I: float = 0.0) -> float:
    return _pH_alfa0(alvo, T_C, I, atividade)


def carga_liquida(pH: float, CT_molL: float, T_C: float = 25.0, atividade: bool = False) -> float:
    """[Na+]-[Cl-] (mol/L) exigido pelo balanco de carga para pH e CT dados."""
    return na_de_pH_ct(pH, CT_molL, T_C, atividade)


def pH_da_carga(net_molL: float, CT_molL: float, T_C: float = 25.0) -> float:
    """pH (solucao ideal) dado [Na+]-[Cl-] (pode ser negativo = excesso de acido)."""
    return especiar(net_molL, 0.0, CT_molL, T_C, False)["pH"]


# --------------------------------------------------------------------------- #
# Corrente 5
# --------------------------------------------------------------------------- #
def descrever_corrente5(pH5: float, CT5_molm3: float, Q5_m3s: float, T_C: float = 25.0,
                        atividade: bool = False, na_naoh_molL: float | None = None) -> dict:
    """Composicao da corrente 5 (antes de M1). Na+ vem do balanco de carga (pH5, CT5); se a NaOH
    efetivamente introduzida for informada, devolve tambem a diferenca (conservacao de Na)."""
    ct = CT5_molm3 / 1000.0
    na = na_de_pH_ct(pH5, ct, T_C, atividade)
    e = especiar(na, 0.0, ct, T_C, atividade)
    I = e["I"]
    d = dict(pH=e["pH"], CT_molm3=CT5_molm3, Na_molL=na, alcalinidade_eq_m3=na * 1000.0,
             H2CO3_molm3=e["CO2aq"] * 1000, HCO3_molm3=e["HCO3"] * 1000, CO3_molm3=e["CO3"] * 1000,
             OH_molm3=e["OH"] * 1000, a0=e["a0"], a1=e["a1"], a2=e["a2"], I_molL=I,
             tampao_mol_m3_pH=float(capacidade_tamponante(e["pH"], ct, T_C, I, atividade)) * 1000.0,
             Q_L_h=Q5_m3s * 3.6e6, CO2_carbono_mol_s=CT5_molm3 * Q5_m3s)
    if na_naoh_molL is not None:
        d["Na_NaOH_molL"] = na_naoh_molL
        d["dif_rel_Na"] = (na - na_naoh_molL) / na_naoh_molL if na_naoh_molL else float("nan")
    return d


# --------------------------------------------------------------------------- #
# M1 - demanda minima de HCl
# --------------------------------------------------------------------------- #
def m1_acidificar(pH5: float, CT5_molm3: float, Q5_m3s: float, alvo_alfa0: float = 0.99,
                  c_HCl_molL: float = 1.0, T_C: float = 25.0, atividade: bool = False,
                  co2_captado_mol_s: float | None = None, na5_molL: float | None = None) -> dict:
    """Menor n_HCl (corrente 6, HCl de concentracao c_HCl) que leva a corrente 7 a alfa0 >= alvo."""
    if c_HCl_molL <= 0:
        raise ValueError("c_HCl deve ser > 0")
    ct5 = CT5_molm3 / 1000.0
    na5 = na5_molL if na5_molL is not None else na_de_pH_ct(pH5, ct5, T_C, atividade)
    e5 = especiar(na5, 0.0, ct5, T_C, atividade)

    def estado(x):                      # x = mol HCl por litro de corrente 5
        V = 1.0 + x / c_HCl_molL        # litros de corrente 7 por litro de corrente 5
        return especiar(na5 / V, x / V, ct5 / V, T_C, atividade), V

    ja = e5["a0"] >= alvo_alfa0
    if ja:
        x = 0.0
    else:
        hi = max(na5, 0.0) + ct5 + 1e-3
        for _ in range(60):
            if estado(hi)[0]["a0"] >= alvo_alfa0:
                break
            hi *= 2.0
        x = brentq(lambda v: estado(v)[0]["a0"] - alvo_alfa0, 0.0, hi, xtol=1e-15, rtol=1e-13)
    e7, V = estado(x)

    Q5 = Q5_m3s * 1000.0                        # L/s
    nHCl = x * Q5                               # mol/s
    Q6 = nHCl / c_HCl_molL                      # L/s
    Q7 = Q5 * V                                 # L/s
    captado = co2_captado_mol_s if co2_captado_mol_s is not None else CT5_molm3 * Q5_m3s
    return dict(
        pH5=pH5, CT5_molm3=CT5_molm3, Na5_molL=na5, alvo_alfa0=alvo_alfa0, c_HCl_molL=c_HCl_molL,
        pH_alvo=pH_para_alfa0(alvo_alfa0, T_C, e7["I"], atividade),
        nHCl_mol_s=nHCl, mHCl_g_s=nHCl * M_HCL, mHCl_kg_h=nHCl * M_HCL * 3.6,
        HCl_por_L_corr5_mol=x, Q6_L_h=Q6 * 3600.0, Q7_L_h=Q7 * 3600.0, diluicao_pct=Q6 / Q5 * 100.0,
        pH7=e7["pH"], alfa0_7=e7["a0"], alfa1_7=e7["a1"], alfa2_7=e7["a2"],
        CT7_molm3=e7["ct"] * 1000.0, CO2aq7_molm3=e7["CO2aq"] * 1000.0, Cl7_molL=e7["cl"], Na7_molL=e7["na"],
        forca_ionica_M=e7["I"], ja_acido=bool(ja), alfa0_5=e5["a0"], T_C=T_C, atividade=atividade,
        HCl_por_CO2_captado=(nHCl / captado) if captado > 0 else float("inf"),
    )


def hcl_forma_fechada_ideal(pH5, CT5_molm3, Q5_m3s, alvo=0.99, c_HCl=1.0, T_C=25.0) -> float:
    """Verificacao analitica (solucao ideal): mol/s de HCl pela forma fechada do balanco de carga."""
    from quimica_carbonato import constantes
    K1, K2, KW = constantes(T_C)
    ct, na = CT5_molm3 / 1000.0, na_de_pH_ct(pH5, CT5_molm3 / 1000.0, T_C)
    r = (1 - alvo) / alvo
    H = (K1 + np.sqrt(K1 ** 2 + 4 * r * K1 * K2)) / (2 * r)
    a0, a1, a2 = alfas_de_pH(-np.log10(H), T_C)
    dH = H - KW / H
    return max((na - ct * (a1 + 2 * a2) + dH) / (1 - dH / c_HCl), 0.0) * Q5_m3s * 1000.0


# --------------------------------------------------------------------------- #
# Recuperacao de CO2 (equilibrio termodinamico)
# --------------------------------------------------------------------------- #
def _estado7(m1: dict):
    return m1["Na7_molL"], m1["Cl7_molL"], m1["CT7_molm3"] / 1000.0, m1["Q7_L_h"] / 3600.0   # mol/L, L/s


def recuperacao_reservatorio(m1: dict, y_gas: float, P_atm: float = 1.0, T_C: float | None = None,
                             atividade: bool | None = None, kH25: float = 0.034) -> dict:
    """MODELO (a): equilibrio com reservatorio gasoso infinito de composicao y_gas a P_atm.
    [CO2(aq)]_eq = kH(T) * y_gas * P.  Flash fechado em carga (Na+, Cl- fixos)."""
    T_C = m1["T_C"] if T_C is None else T_C
    atv = m1["atividade"] if atividade is None else atividade
    na, cl, ct7, Q7 = _estado7(m1)
    kH = kH_T(T_C, kH25)
    Csat = kH * y_gas * P_atm
    co2 = lambda ct: especiar(na, cl, ct, T_C, atv)["CO2aq"]
    co2_7 = co2(ct7)
    if co2_7 <= Csat:
        ct_eq, frac = ct7, 0.0
    elif Csat <= 0.0:
        ct_eq, frac = 0.0, 1.0
    else:
        ct_eq = brentq(lambda c: co2(c) - Csat, 0.0, ct7, xtol=1e-16)
        frac = 1.0 - ct_eq / ct7
    return dict(modelo="reservatório", y_gas=y_gas, P_atm=P_atm, T_C=T_C,
                CO2aq7_molm3=co2_7 * 1000.0, P_eq_atm=co2_7 / kH, Csat_molm3=Csat * 1000.0,
                frac_degasada=frac, recuperacao_pct=frac * 100.0,
                liberavel_mol_s=(ct7 - ct_eq) * Q7, remanescente_mol_s=ct_eq * Q7,
                dissolvido_mol_s=ct7 * Q7, CT_eq_molm3=ct_eq * 1000.0,
                pH_eq=especiar(na, cl, ct_eq, T_C, atv)["pH"] if ct_eq > 0 else float("nan"))


def recuperacao_gas_finito(m1: dict, G_gas_mol_s: float, y_in_gas: float, P_atm: float = 1.0,
                           T_C: float | None = None, atividade: bool | None = None,
                           kH25: float = 0.034) -> dict:
    """MODELO (b): equilibrio em um estagio com balanco de CO2 nas duas fases.
       CO2 sai do liquido: R = Q7 (CT7 - CT_liq);  gas de saida: y_out = (G*y_in + R)/(G + R);
       equilibrio: [CO2(aq)](CT_liq) = kH * y_out * P.  (inerte do gas conservado)"""
    T_C = m1["T_C"] if T_C is None else T_C
    atv = m1["atividade"] if atividade is None else atividade
    na, cl, ct7, Q7 = _estado7(m1)
    kH = kH_T(T_C, kH25)

    def y_out(ct):
        R = Q7 * (ct7 - ct)
        return (G_gas_mol_s * y_in_gas + R) / (G_gas_mol_s + R)

    h = lambda ct: especiar(na, cl, ct, T_C, atv)["CO2aq"] - kH * P_atm * y_out(ct)
    if h(ct7) <= 0.0:                       # gas ja mais concentrado que o equilibrio do liquido
        ct_eq = ct7
    else:
        ct_eq = brentq(h, 0.0, ct7, xtol=1e-16)
    R = Q7 * (ct7 - ct_eq)
    return dict(modelo="gás finito", G_gas_mol_s=G_gas_mol_s, y_in_gas=y_in_gas, P_atm=P_atm, T_C=T_C,
                liberavel_mol_s=R, remanescente_mol_s=Q7 * ct_eq, dissolvido_mol_s=Q7 * ct7,
                recuperacao_pct=R / (Q7 * ct7) * 100.0 if ct7 > 0 else 0.0, y_gas_saida=float(y_out(ct_eq)),
                CT_eq_molm3=ct_eq * 1000.0, CO2aq_eq_molm3=especiar(na, cl, ct_eq, T_C, atv)["CO2aq"] * 1000.0,
                pH_eq=especiar(na, cl, ct_eq, T_C, atv)["pH"] if ct_eq > 0 else float("nan"),
                G_gas_saida_mol_s=G_gas_mol_s + R, L_sobre_G=(Q7 / G_gas_mol_s) if G_gas_mol_s else float("inf"))


def degasagem(res_m1: dict, y_gas: float, P_atm: float = 1.0, T_C: float = 25.0, kH25: float = 0.034) -> dict:
    """Interface da versao anterior (reservatorio infinito)."""
    r = recuperacao_reservatorio(res_m1, y_gas, P_atm, T_C, None, kH25)
    return dict(frac_degasada=r["frac_degasada"], Csat_molm3=r["Csat_molm3"], P_eq_atm=r["P_eq_atm"],
                CT_eq_molm3=r["CT_eq_molm3"], pH_eq=r["pH_eq"])


# --------------------------------------------------------------------------- #
# Conservacao e consistencia
# --------------------------------------------------------------------------- #
def verificar_conservacao(m1: dict, rec_finito: dict | None = None) -> dict:
    """Residuos (devem ser ~0). Unidades: mol/s (balancos) ou mol/L (carga)."""
    na7, cl7, ct7, Q7 = _estado7(m1)
    Q5 = m1["Q7_L_h"] / 3600.0 - m1["Q6_L_h"] / 3600.0
    e7 = especiar(na7, cl7, ct7, m1["T_C"], m1["atividade"])
    out = dict(
        carbono_5_7=ct7 * Q7 - m1["CT5_molm3"] / 1000.0 * Q5,
        sodio_5_7=na7 * Q7 - m1["Na5_molL"] * Q5,
        cloreto_HCl_7=cl7 * Q7 - m1["nHCl_mol_s"],
        eletroneutralidade_molL=na7 + e7["H"] - cl7 - e7["OH"] - e7["HCO3"] - 2 * e7["CO3"],
        soma_alfas=m1["alfa0_7"] + m1["alfa1_7"] + m1["alfa2_7"] - 1.0,
        massa_vs_molar_g_s=m1["mHCl_g_s"] - m1["nHCl_mol_s"] * M_HCL,
        pH7_consistente=m1["pH7"] - e7["pH"],
    )
    if rec_finito is not None:
        kH = kH_T(rec_finito["T_C"])
        out["carbono_entre_fases"] = (rec_finito["liberavel_mol_s"] + rec_finito["remanescente_mol_s"]
                                      - rec_finito["dissolvido_mol_s"])
        out["henry_finito"] = (rec_finito["CO2aq_eq_molm3"] / 1000.0
                               - kH * rec_finito["P_atm"] * rec_finito["y_gas_saida"]) if rec_finito["liberavel_mol_s"] > 0 else 0.0
        out["carbono_gas"] = (rec_finito["G_gas_saida_mol_s"] * rec_finito["y_gas_saida"]
                              - rec_finito["G_gas_mol_s"] * rec_finito["y_in_gas"] - rec_finito["liberavel_mol_s"])
    return out


# --------------------------------------------------------------------------- #
# Pipeline C1 -> corrente 5 -> M1 -> corrente 7 -> recuperacao
# --------------------------------------------------------------------------- #
def cenario(y_in_pct: float, pH4: float | None = None, base: Params | None = None, alvo_alfa0: float = 0.99,
            c_HCl_molL: float = 1.0, P_atm: float = 1.0, *, naoh_M: float | None = None,
            T_C: float | None = None, atividade: bool = False, y_gas: float = Y_AR,
            G_gas_mol_s: float | None = None) -> dict:
    """Roda a cadeia completa. A corrente 4 e definida por pH4 (-> [NaOH]) ou diretamente por naoh_M."""
    base = base or Params()
    if T_C is not None:
        base = replace(base, T_C=T_C)
    naoh = naoh_M if naoh_M is not None else naoh_para_pH(pH4)
    c1 = simular(replace(base, y_in=y_in_pct / 100.0, naoh_M=naoh, pH_fixo=None))
    CT5 = c1["CT_saida_liquido"]
    pH5 = especiar(naoh, 0.0, CT5 / 1000.0, base.T_C, atividade)["pH"]           # pH exato (Na+ = NaOH, conservado)
    s5 = descrever_corrente5(pH5, CT5, base.Ql, base.T_C, atividade, naoh)
    m1 = m1_acidificar(pH5, CT5, base.Ql, alvo_alfa0, c_HCl_molL, base.T_C, atividade,
                       co2_captado_mol_s=c1["removido_mols"], na5_molL=s5["Na_molL"])
    rec = {k: recuperacao_reservatorio(m1, y, P_atm, base.T_C, atividade, base.kH25) for k, y in GAS_PADRAO.items()}
    rec_sel = recuperacao_reservatorio(m1, y_gas, P_atm, base.T_C, atividade, base.kH25)
    fin = recuperacao_gas_finito(m1, G_gas_mol_s, y_gas, P_atm, base.T_C, atividade, base.kH25) if G_gas_mol_s else None
    ar, co2p = rec["Ar atmosférico (420 ppm)"], rec["CO₂ puro (100%)"]
    out = dict(
        y_CO2_entrada_pct=y_in_pct, pH_corrente4=pH4 if pH4 is not None else 14 + np.log10(naoh), NaOH_molL=naoh,
        T_C=base.T_C, remocao_C1_pct=c1["remocao_pct"], NaOH_consumida_pct=c1["naoh_consumido_pct"],
        NaOH_mol_s=naoh * base.Ql * 1000.0, CO2_captado_mol_s=c1["removido_mols"],
        NaOH_por_CO2_mol_mol=(naoh * base.Ql * 1000.0 / c1["removido_mols"]) if c1["removido_mols"] > 0 else float("inf"),
        pH_corrente5=s5["pH"], CT_corrente5_molm3=CT5, alfa0_5=s5["a0"], alfa1_5=s5["a1"], alfa2_5=s5["a2"],
        alcalinidade5_eq_m3=s5["alcalinidade_eq_m3"], tampao5_mol_m3_pH=s5["tampao_mol_m3_pH"],
        Na_recuperado_molL=s5["Na_molL"], pH_alvo_corr7=m1["pH_alvo"], pH_corrente7=m1["pH7"],
        alfa0_corrente7=m1["alfa0_7"], alfa1_7=m1["alfa1_7"], alfa2_7=m1["alfa2_7"], forca_ionica7_M=m1["forca_ionica_M"],
        HCl_mol_s=m1["nHCl_mol_s"], HCl_g_s=m1["mHCl_g_s"], HCl_kg_h=m1["mHCl_kg_h"],
        HCl_por_CO2_mol_mol=m1["HCl_por_CO2_captado"], Q6_L_h=m1["Q6_L_h"], diluicao_pct=m1["diluicao_pct"],
        CT_corrente7_molm3=m1["CT7_molm3"], H2CO3_corrente7_molm3=m1["CO2aq7_molm3"], P_eq_CO2_atm=ar["P_eq_atm"],
        Csat_ar_molm3=ar["Csat_molm3"], degas_para_ar_pct=ar["recuperacao_pct"],
        Csat_CO2puro_molm3=co2p["Csat_molm3"], degas_para_CO2puro_pct=co2p["recuperacao_pct"],
        rec_baixoCO2_pct=rec["Baixo CO₂ (1%)"]["recuperacao_pct"], rec_intermediario_pct=rec["CO₂ intermediário (10%)"]["recuperacao_pct"],
        rec_selecionado_pct=rec_sel["recuperacao_pct"], liberavel_selecionado_mol_s=rec_sel["liberavel_mol_s"],
    )
    if fin:
        out.update(rec_finito_pct=fin["recuperacao_pct"], y_gas_saida_finito=fin["y_gas_saida"], liberavel_finito_mol_s=fin["liberavel_mol_s"])
    out["_objetos"] = dict(c1=c1, s5=s5, m1=m1, rec=rec, rec_sel=rec_sel, fin=fin)
    return out


def varrer_cenarios(y_lista=(5.0, 10.0, 15.0, 23.31, 40.0), pH4_lista=(10.0, 11.0, 12.0, 13.0), **kw) -> pd.DataFrame:
    linhas = []
    for ph in pH4_lista:
        for y in y_lista:
            r = cenario(y, ph, **kw); r.pop("_objetos"); linhas.append(r)
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- #
# Otimizacao multicriterio (nao escolhe so pela maior recuperacao)
# --------------------------------------------------------------------------- #
OBJETIVOS = {"remocao_C1_pct": "max", "NaOH_por_CO2_mol_mol": "min",
             "HCl_por_CO2_mol_mol": "min", "rec_selecionado_pct": "max"}


def pareto(df: pd.DataFrame, objetivos: dict | None = None) -> pd.Series:
    """True para pontos nao dominados (nenhum outro e >= em todos os objetivos e > em algum)."""
    obj = objetivos or OBJETIVOS
    M = np.column_stack([df[c].to_numpy(float) * (1 if s == "max" else -1) for c, s in obj.items()])
    nd = np.ones(len(df), bool)
    for i in range(len(df)):
        dom = np.all(M >= M[i], axis=1) & np.any(M > M[i], axis=1)
        nd[i] = not dom.any()
    return pd.Series(nd, index=df.index, name="pareto")


def pontuacao(df: pd.DataFrame, pesos: dict | None = None, objetivos: dict | None = None) -> pd.Series:
    """Nota 0-1 (min-max por objetivo, ponderada). Pesos iguais por padrao."""
    obj = objetivos or OBJETIVOS
    pesos = pesos or {c: 1.0 for c in obj}
    tot, score = sum(pesos.values()), np.zeros(len(df))
    for c, s in obj.items():
        v = df[c].replace([np.inf, -np.inf], np.nan).astype(float)
        lo, hi = v.min(), v.max()
        n = (v - lo) / (hi - lo) if hi > lo else pd.Series(0.5, index=df.index)
        score += pesos[c] / tot * (n if s == "max" else 1.0 - n).fillna(0).to_numpy()
    return pd.Series(score, index=df.index, name="pontuacao")


if __name__ == "__main__":
    import sys
    df = varrer_cenarios()
    pd.set_option("display.width", 250, "display.max_columns", 40)
    print(df[["y_CO2_entrada_pct", "pH_corrente4", "remocao_C1_pct", "pH_corrente5", "CT_corrente5_molm3", "HCl_mol_s",
              "HCl_kg_h", "HCl_por_CO2_mol_mol", "degas_para_ar_pct"]].round(5).to_string(index=False))
    if len(sys.argv) > 1:
        df.to_csv(sys.argv[1], index=False, sep=";", decimal=",")
        print("salvo em", sys.argv[1])
