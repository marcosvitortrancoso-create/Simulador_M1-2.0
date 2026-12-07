"""
Testes do simulador integrado (C1 -> M1 -> recuperacao).   Executar:  python teste_integrado.py
Preserva e amplia teste_validacao.py (C1) e teste_m1.py (M1), que continuam validos.
"""
import os
from dataclasses import replace

import numpy as np
import pandas as pd

from modelo_m1 import (GAS_PADRAO, Y_AR, cenario, descrever_corrente5, hcl_forma_fechada_ideal, m1_acidificar,
                       pareto, pontuacao, recuperacao_gas_finito, recuperacao_reservatorio, varrer_cenarios,
                       verificar_conservacao)
from quimica_carbonato import (M_HCL, A_debye, alfas_de_pH, constantes, especiar, kH_T, na_de_pH_ct, pK_T,
                               pH_para_alfa0, _pk1_pb, _pk2_pb, _pkw_corr)

ok = True


def checa(nome, cond, det=""):
    global ok
    ok &= bool(cond)
    print(f"[{'OK' if cond else 'FALHOU'}] {nome} {det}")


# 1) Temperatura: correlacoes x valores tabelados tipicos (pK1, pK2, pKw)
tab = {0: (6.58, 10.63, 14.94), 10: (6.46, 10.49, 14.53), 25: (6.35, 10.33, 14.00), 40: (6.30, 10.22, 13.54), 50: (6.29, 10.17, 13.26)}
dmax = max(max(abs(_pk1_pb(T + 273.15) - a), abs(_pk2_pb(T + 273.15) - b), abs(_pkw_corr(T + 273.15) - c))
           for T, (a, b, c) in tab.items())
checa("pK1, pK2, pKw (0-50 C) reproduzem valores tabelados (|dif| < 0,02)", dmax < 0.02, f"-> max {dmax:.3f}")
checa("constantes a 25 C identicas as do projeto (6,35 / 10,33 / 14,00)", pK_T(25.0) == (6.35, 10.33, 14.0))
checa("kH(25 C) = 0,034 e decresce com T", kH_T(25.0) == 0.034 and kH_T(15) > kH_T(25) > kH_T(35),
      f"-> {kH_T(15):.4f} > {kH_T(25):.4f} > {kH_T(35):.4f}")
checa("A de Debye-Huckel ~0,51 a 25 C", abs(A_debye(25.0) - 0.5116) < 0.003)

# 2) Especiacao: soma de alfas, eletroneutralidade
res_max = 0.0
for T in (5, 25, 45):
    for atv in (False, True):
        for na, cl, ct in [(0.1, 0, 2e-4), (1e-3, 0, 3e-3), (0.05, 0.049, 1e-3), (0.0, 0.0, 1e-3), (0.02, 0.0199, 5e-4)]:
            e = especiar(na, cl, ct, T, atv)
            res_max = max(res_max, abs(na + e["H"] - cl - e["OH"] - e["HCO3"] - 2 * e["CO3"]) / max(na, 1e-6),
                          abs(e["a0"] + e["a1"] + e["a2"] - 1))
checa("Eletroneutralidade e soma de alfas = 1 (T 5-45 C, ideal e Davies)", res_max < 1e-10, f"-> {res_max:.1e}")
a = alfas_de_pH(np.linspace(0, 14, 50))
checa("alfas somam 1 em todo o pH", np.allclose(a[0] + a[1] + a[2], 1.0))
checa("pH(Na, CT) e Na(pH, CT) sao inversos", abs(na_de_pH_ct(especiar(0.03, 0, 1e-3, 25)["pH"], 1e-3, 25) - 0.03) < 1e-12)
checa("pH* de alfa0 = 0,99: 4,354 (25 C); sobe a baixa T e cai com Davies",
      abs(pH_para_alfa0(0.99) - 4.3544) < 1e-3 and pH_para_alfa0(0.99, 15) > pH_para_alfa0(0.99) and pH_para_alfa0(0.99, 25, 0.09, True) < 4.3)

# 3) M1: raiz = forma fechada (ideal); minimalidade; unidades
for T in (15.0, 25.0, 40.0):
    for c in (0.1, 1.0, 6.0):
        for pH5, ct in [(13.0, 0.2), (11.0, 0.3), (9.0, 0.05), (7.2, 0.12)]:
            m = m1_acidificar(pH5, ct, 7.78e-5, 0.99, c, T)
            f = hcl_forma_fechada_ideal(pH5, ct, 7.78e-5, 0.99, c, T)
            assert abs(m["nHCl_mol_s"] / f - 1) < 1e-8, (T, c, pH5, m["nHCl_mol_s"], f)
checa("HCl por raiz = forma fechada ideal (3 T x 3 c_HCl x 4 correntes 5)", True)
m = m1_acidificar(13.0, 0.19, 7.78e-5, 0.99, 1.0)
menos = m1_acidificar(13.0, 0.19, 7.78e-5, 0.99, 1.0)  # mesma entrada
x = m["HCl_por_L_corr5_mol"]
from quimica_carbonato import especiar as esp
est = lambda xx: esp(m["Na5_molL"] / (1 + xx), xx / (1 + xx), 0.19e-3 / (1 + xx))["a0"]
checa("HCl e o MINIMO: alfa0(x) >= 0,99 e alfa0(x - 0,01%) < 0,99", est(x) >= 0.99 - 1e-12 and est(x * (1 - 1e-4)) < 0.99)
checa("alfa0 da corrente 7 >= 99%", m["alfa0_7"] >= 0.99 - 1e-10, f"-> {m['alfa0_7']:.6f}")
checa("unidades: g/s = mol/s x 36,461; kg/h = g/s x 3,6; Q6 = n/c", abs(m["mHCl_g_s"] - m["nHCl_mol_s"] * M_HCL) < 1e-15
      and abs(m["mHCl_kg_h"] - m["mHCl_g_s"] * 3.6) < 1e-12 and abs(m["Q6_L_h"] - m["nHCl_mol_s"] / m["c_HCl_molL"] * 3600) < 1e-9)
ja = m1_acidificar(4.0, 0.2, 7.78e-5, 0.99, 1.0)
checa("corrente 5 ja com alfa0 >= 99% -> HCl = 0 (sinalizado)", ja["nHCl_mol_s"] == 0 and ja["ja_acido"])
c_baixa = m1_acidificar(13.0, 0.19, 7.78e-5, 0.99, 0.1)
c_alta = m1_acidificar(13.0, 0.19, 7.78e-5, 0.99, 12.0)
checa("c_HCl maior -> menor vazao e menor diluicao (mesmo n_HCl)", c_alta["Q6_L_h"] < c_baixa["Q6_L_h"] and c_alta["diluicao_pct"] < c_baixa["diluicao_pct"]
      and abs(c_alta["nHCl_mol_s"] / c_baixa["nHCl_mol_s"] - 1) < 1e-3,
      f"-> Q6 {c_baixa['Q6_L_h']:.0f} -> {c_alta['Q6_L_h']:.1f} L/h")

# 4) Conservacao em cenarios completos (ideal/Davies, varias T)
pior = 0.0
for kw in [dict(), dict(atividade=True), dict(T_C=15.0), dict(T_C=40.0, atividade=True), dict(c_HCl_molL=0.2)]:
    for y, ph in [(5.0, 10.0), (23.31, 12.0), (40.0, 13.0)]:
        o = cenario(y, ph, G_gas_mol_s=1e-4, y_gas=0.01, **kw)
        cons = verificar_conservacao(o["_objetos"]["m1"], o["_objetos"]["fin"])
        escala = {"carbono_5_7": o["CO2_captado_mol_s"], "sodio_5_7": o["NaOH_mol_s"], "cloreto_HCl_7": o["HCl_mol_s"] + 1e-12,
                  "carbono_entre_fases": o["CO2_captado_mol_s"], "carbono_gas": o["CO2_captado_mol_s"]}
        for k, v in cons.items():
            pior = max(pior, abs(v) / escala.get(k, 1.0))
checa("Conservacao de C, Na, Cl, carga, alfas, Henry e C entre fases (15 cenarios)", pior < 1e-9, f"-> pior residuo relativo {pior:.1e}")

# 5) Na+ da corrente 5: balanco de carga x NaOH introduzida
o = cenario(23.31, 11.0, atividade=True)
checa("Na+ pelo balanco de carga (pH5, CT5) = NaOH introduzida (conservacao de Na, c/ atividade)", abs(o["_objetos"]["s5"]["dif_rel_Na"]) < 1e-9)

# 6) Recuperacao: Henry, limites, reservatorio x gas finito
m1 = o["_objetos"]["m1"]
for nome, y in GAS_PADRAO.items():
    r = recuperacao_reservatorio(m1, y)
    if r["liberavel_mol_s"] > 0:
        e = especiar(m1["Na7_molL"], m1["Cl7_molL"], r["CT_eq_molm3"] / 1000, 25.0, True)
        assert abs(e["CO2aq"] * 1000 - r["Csat_molm3"]) < 1e-9 * max(1, r["Csat_molm3"]), nome
    assert 0 <= r["recuperacao_pct"] <= 100
checa("Henry: [CO2(aq)] apos o flash = kH*y*P em todos os gases; 0 <= recuperacao <= 100", True)
r_inf = recuperacao_reservatorio(m1, Y_AR)
r_G = recuperacao_gas_finito(m1, 1e3, Y_AR)
checa("gas finito -> reservatorio quando G -> infinito", abs(r_G["recuperacao_pct"] - r_inf["recuperacao_pct"]) < 0.5,
      f"-> {r_G['recuperacao_pct']:.2f}% vs {r_inf['recuperacao_pct']:.2f}%")
pequeno = recuperacao_gas_finito(m1, 1e-5, Y_AR)
checa("gas finito recupera MENOS que o reservatorio e y_saida <= equilibrio com a corrente 7",
      pequeno["recuperacao_pct"] < r_inf["recuperacao_pct"] and pequeno["y_gas_saida"] <= r_inf["P_eq_atm"] + 1e-12)
checa("liquido ja em equilibrio com gas mais rico -> nada libera (nao absorve)", recuperacao_gas_finito(m1, 1e-3, 1.0)["liberavel_mol_s"] == 0.0)

# 7) Regressao: reproduz o CSV entregue antes (25 C, ideal)
if os.path.exists("resultados_M1_cenarios.csv"):
    ant = pd.read_csv("resultados_M1_cenarios.csv", sep=";", decimal=",")
    novo = varrer_cenarios()
    dif = max(np.max(np.abs(novo[c].to_numpy(float) / ant[c].to_numpy(float) - 1))
              for c in ("HCl_mol_s", "pH_corrente5", "CT_corrente5_molm3", "pH_corrente7", "degas_para_ar_pct"))
    checa("regressao: 20 cenarios identicos ao CSV anterior (25 C, ideal)", dif < 1e-9, f"-> dif max {dif:.1e}")

# 8) Otimizacao multicriterio
df = varrer_cenarios(y_lista=(5.0, 23.31, 40.0), pH4_lista=(10.0, 12.0, 13.0))
pf = pareto(df)
sc = pontuacao(df)
checa("Pareto: ha pontos nao dominados e a melhor nota esta no conjunto", pf.any() and pf[sc.idxmax()])

print("\nRESULTADO GERAL:", "TUDO OK" if ok else "HA FALHAS")
raise SystemExit(0 if ok else 1)
