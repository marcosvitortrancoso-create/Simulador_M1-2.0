"""
Simulador integrado: captura de CO2 (C1) -> acidificacao (M1) -> recuperacao de CO2.
Executar:   streamlit run app_integrado.py
"""
from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from modelo_contactor import Params
from modelo_m1 import (GAS_PADRAO, OBJETIVOS, Y_AR, cenario, m1_acidificar, naoh_para_pH, pareto, pontuacao,
                       recuperacao_gas_finito, recuperacao_reservatorio, verificar_conservacao)
from quimica_carbonato import (alfas_de_pH, capacidade_tamponante, constantes, especiar, kH_T, pK_T)

st.set_page_config(page_title="Simulador integrado CO2 — NaOH / membranas / ED", layout="wide")


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def rodar(cfg: dict) -> dict:
    kw = dict(cfg["kw"])
    return cenario(cfg["y_in_pct"], None, Params(**cfg["base"]), **kw)


@st.cache_data(show_spinner="Calculando a grade de cenários...")
def grade(cfg: dict, ys: tuple, phs: tuple) -> pd.DataFrame:
    linhas = []
    for ph in phs:
        for y in ys:
            c = dict(cfg, y_in_pct=y, kw=dict(cfg["kw"], naoh_M=naoh_para_pH(ph)))
            r = rodar(c).copy()
            r.pop("_objetos"); r["pH_corrente4"] = ph
            linhas.append(r)
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
sb = st.sidebar
sb.title("Condições de operação")
sb.subheader("Captura (C1)")
y_in_pct = sb.number_input("CO₂ na alimentação gasosa (% molar)", 0.1, 100.0, 23.31, 0.5, format="%.2f")
G_umol = sb.number_input("Vazão molar de gás (µmol/s)", 0.1, 1e5, 65.0, 5.0, format="%.1f")
Ql_Lh = sb.number_input("Vazão de líquido (L/h)", 0.1, 20000.0, 280.0, 10.0, format="%.1f")
modo = sb.radio("Quantidade de NaOH definida por", ["pH da corrente 4", "[NaOH] (log)"], horizontal=True)
if modo == "pH da corrente 4":
    pH4 = sb.slider("pH da corrente 4", 9.0, 14.0, 13.0, 0.1)
    naoh_M = naoh_para_pH(pH4)
else:
    naoh_M = float(10 ** sb.slider("log₁₀ [NaOH] (mol/L)", -5.0, 0.3, -1.0, 0.1))
sb.caption(f"[NaOH] = {naoh_M:.3e} mol/L  →  {naoh_M * Ql_Lh / 3600:.3e} mol/s de NaOH ({naoh_M * Ql_Lh / 3600 * 39.997 * 3.6:.3f} kg/h)")
T_C = sb.number_input("Temperatura (°C)", 0.0, 60.0, 25.0, 1.0, format="%.1f")
with sb.expander("Geometria e gás de alimentação"):
    N_fib = st.number_input("Nº de fibras", 1, 100000, 118)
    d_mm = st.number_input("Diâmetro da fibra (mm)", 0.05, 10.0, 1.0, 0.05)
    L_m = st.number_input("Comprimento (m)", 0.01, 5.0, 0.27, 0.01)
    P_c1 = st.number_input("Pressão do gás em C1 (atm)", 0.5, 20.0, 1.0, 0.1)

sb.subheader("Acidificação (M1)")
alvo = sb.slider("Critério α₀ = [H₂CO₃*]/CT  ≥", 0.90, 0.999, 0.99, 0.001, format="%.3f")
c_HCl = sb.number_input("Concentração do HCl na corrente 6 (mol/L)", 0.05, 12.0, 1.0, 0.05)
dil_max = sb.number_input("Diluição máxima aceitável (Q6/Q5, %)", 0.1, 100.0, 15.0, 0.5)
atividade = sb.toggle("Coeficientes de atividade (Davies)", value=False,
                      help="Valido até I ≈ 0,5 mol/L. O pH passa a ser −log aH (leitura do pH-metro).")

sb.subheader("Recuperação de CO₂")
nome_gas = sb.selectbox("Gás em contato", list(GAS_PADRAO) + ["Personalizado"], index=0)
y_gas = (sb.number_input("CO₂ no gás (% molar)", 0.0, 100.0, 5.0, 0.1) / 100.0 if nome_gas == "Personalizado"
         else GAS_PADRAO[nome_gas])
P_rec = sb.number_input("Pressão total na recuperação (atm)", 0.05, 10.0, 1.0, 0.05)
modelo_rec = sb.radio("Modelo de equilíbrio", ["Reservatório (gás infinito)", "Gás finito (balanço nas duas fases)"])
G_gas = sb.number_input("Vazão do gás de contato (mmol/s)", 1e-4, 1e4, 0.1, 0.05, format="%.4f") * 1e-3 \
    if modelo_rec.startswith("Gás finito") else None

base = Params(y_in=y_in_pct / 100, G_in=G_umol * 1e-6, Ql_Lh=Ql_Lh, N_fib=int(N_fib), d=d_mm * 1e-3, L=L_m,
              P_atm=P_c1, T_C=T_C)
cfg = dict(y_in_pct=y_in_pct, base=asdict(base),
           kw=dict(alvo_alfa0=alvo, c_HCl_molL=c_HCl, P_atm=P_rec, naoh_M=naoh_M, T_C=T_C,
                   atividade=atividade, y_gas=y_gas, G_gas_mol_s=G_gas))
try:
    R = rodar(cfg)
except Exception as ex:                                   # noqa: BLE001
    st.error(f"Não foi possível resolver o cenário: {ex}")
    st.stop()
O = R["_objetos"]
c1, s5, m1, rec, rec_sel, fin = O["c1"], O["s5"], O["m1"], O["rec"], O["rec_sel"], O["fin"]
pH_tgt = m1["pH_alvo"]

st.title("Captura de CO₂ → acidificação → recuperação")
st.caption("C1 → (5) → M1 ← (6: HCl do ED) → (7) → C2.  Resultados de recuperação são LIMITES TERMODINÂMICOS (equilíbrio), "
           "não a recuperação efetiva, que depende da transferência de massa em C2 (não modelada).")

avisos = []
if naoh_M > 0.1 + 1e-9:
    avisos.append("pH da corrente 4 acima de 13: o fator de enriquecimento e(pH) da planilha só foi calibrado até pH 13 e fica travado nesse valor.")
if R["NaOH_consumida_pct"] is not None and R["NaOH_consumida_pct"] > 90:
    avisos.append("Alcalinidade da corrente 4 praticamente esgotada em C1 (pH₅ desabou): o carregamento é limitado pela NaOH.")
if m1["diluicao_pct"] > dil_max:
    avisos.append(f"Diluição de {m1['diluicao_pct']:.1f}% (Q6/Q5) acima do limite de {dil_max:g}%: use HCl mais concentrado.")
if atividade and m1["forca_ionica_M"] > 0.5:
    avisos.append(f"Força iônica {m1['forca_ionica_M']:.2f} mol/L: acima da faixa de validade de Davies (~0,5).")
if (not atividade) and m1["forca_ionica_M"] > 0.05:
    avisos.append(f"Força iônica {m1['forca_ionica_M']:.2f} mol/L: a hipótese de solução ideal gera desvio de ~0,1 unidade de pH (veja a aba Validação).")
if m1["ja_acido"]:
    avisos.append("A corrente 5 já atende ao critério de especiação: não há necessidade de acidificação adicional.")
for a in avisos:
    st.warning(a)

t1, t2, t3, t4, t5, t6 = st.tabs(["1 · Captura e corrente 5", "2 · Especiação e tamponamento", "3 · Acidificação em M1",
                                  "4 · Recuperação de CO₂", "5 · Comparação e otimização", "6 · Validação"])

# ------------------------------- Painel 1 ----------------------------------- #
with t1:
    a, b, c, d, e = st.columns(5)
    a.metric("Eficiência de captura", f"{R['remocao_C1_pct']:.2f} %")
    b.metric("CO₂ captado", f"{R['CO2_captado_mol_s'] * 1e6:.2f} µmol/s")
    c.metric("NaOH alimentada", f"{R['NaOH_mol_s'] * 1e3:.4g} mmol/s")
    d.metric("NaOH consumida em C1", f"{R['NaOH_consumida_pct']:.1f} %" if R["NaOH_consumida_pct"] is not None else "—")
    e.metric("NaOH / CO₂ captado", f"{R['NaOH_por_CO2_mol_mol']:.3g} mol/mol")
    st.subheader("Composição da corrente 5 (saída de C1, entrada de M1)")
    comp = pd.DataFrame({
        "Grandeza": ["pH", "Carbono inorgânico total CT₅", "Na⁺ (balanço de carga)", "Na⁺ (NaOH introduzida)", "Alcalinidade",
                     "H₂CO₃*", "HCO₃⁻", "CO₃²⁻", "OH⁻", "α₀", "α₁", "α₂", "Força iônica", "Capacidade tamponante β",
                     "Vazão", "Fluxo de carbono"],
        "Valor": [s5["pH"], s5["CT_molm3"], s5["Na_molL"] * 1000, s5["Na_NaOH_molL"] * 1000, s5["alcalinidade_eq_m3"],
                  s5["H2CO3_molm3"], s5["HCO3_molm3"], s5["CO3_molm3"], s5["OH_molm3"], s5["a0"], s5["a1"], s5["a2"],
                  s5["I_molL"], s5["tampao_mol_m3_pH"], s5["Q_L_h"], s5["CO2_carbono_mol_s"] * 1e6],
        "Unidade": ["—", "mol/m³", "mol/m³", "mol/m³", "eq/m³", "mol/m³", "mol/m³", "mol/m³", "mol/m³", "—", "—", "—",
                    "mol/L", "mol/m³ por pH", "L/h", "µmol/s"]})
    st.dataframe(comp.style.format({"Valor": "{:.4g}"}), hide_index=True)
    z = c1["z"] * 100
    f = make_subplots(rows=1, cols=3, subplot_titles=("CO₂ no gás (% molar)", "pH do líquido", "Fator de enriquecimento e"))
    f.add_trace(go.Scatter(x=z, y=c1["y"] * 100, line_color="#1f77b4"), 1, 1)
    f.add_trace(go.Scatter(x=z, y=c1["pH"], line_color="#d62728"), 1, 2)
    f.add_trace(go.Scatter(x=z, y=c1["e"], line_color="#2ca02c"), 1, 3)
    f.update_xaxes(title_text="z (cm)"); f.update_layout(height=300, showlegend=False, margin=dict(t=40))
    st.plotly_chart(f)
    st.caption("Em contra-corrente o líquido entra em z = L; o pH da corrente 5 é o do ponto z = 0 (entrada do gás).")

# ------------------------------- Painel 2 ----------------------------------- #
with t2:
    pK1, pK2, _ = pK_T(T_C)
    I_ref = m1["forca_ionica_M"] if atividade else 0.0
    pHs = np.linspace(0, 14, 561)
    a0, a1, a2 = alfas_de_pH(pHs, T_C, I_ref, atividade)
    f = go.Figure()
    for nm, y_, col in (("H₂CO₃* (CO₂ aq.)", a0, "#1f77b4"), ("HCO₃⁻", a1, "#ff7f0e"), ("CO₃²⁻", a2, "#2ca02c")):
        f.add_trace(go.Scatter(x=pHs, y=y_, name=nm, line_color=col))
    for lo, hi, col in ((pK1 - 1, pK1 + 1, "rgba(255,127,14,0.12)"), (pK2 - 1, pK2 + 1, "rgba(44,160,44,0.12)")):
        f.add_vrect(x0=lo, x1=hi, fillcolor=col, line_width=0)
    f.add_hline(y=alvo, line_dash="dot", line_color="gray", annotation_text=f"α₀ = {alvo:g}")
    for nome, ph, cor in (("corrente 5", s5["pH"], "#d62728"), ("corrente 7", m1["pH7"], "#9467bd")):
        f.add_vline(x=ph, line_dash="dash", line_color=cor, annotation_text=f"{nome}: pH {ph:.2f}")
    f.update_layout(height=430, xaxis_title="pH", yaxis_title="fração do CT (α)", legend=dict(orientation="h", y=-0.2),
                    title=f"Distribuição das espécies (pK₁ = {pK1:.2f}, pK₂ = {pK2:.2f} a {T_C:g} °C) — faixas sombreadas = regiões tamponadas (pK ± 1)")
    st.plotly_chart(f)
    st.markdown("**Predominância:** H₂CO₃* para pH < pK₁; HCO₃⁻ entre pK₁ e pK₂; CO₃²⁻ acima de pK₂. "
                "A capacidade tamponante tem máximos em pH ≈ pK₁ e pK₂ e sobe nos extremos (H⁺ e OH⁻ livres).")
    cA, cB = st.columns(2)
    with cA:
        pHb = np.linspace(2, 13.5, 400)
        fb = go.Figure()
        for nm, ct, col in (("corrente 5", s5["CT_molm3"] / 1000, "#d62728"), ("corrente 7", m1["CT7_molm3"] / 1000, "#9467bd")):
            fb.add_trace(go.Scatter(x=pHb, y=capacidade_tamponante(pHb, ct, T_C, I_ref, atividade) * 1000, name=f"CT {nm}", line_color=col))
        fb.update_layout(height=360, xaxis_title="pH", yaxis_title="β (mol/m³ por unidade de pH)", yaxis_type="log",
                         title="Capacidade tamponante β(pH)", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fb)
    with cB:
        na5 = max(s5["Na_molL"], 1e-9)
        razoes = np.logspace(-4, np.log10(2.5), 70)
        pHc = [especiar(na5, 0.0, r_ * na5, T_C, atividade)["pH"] for r_ in razoes]
        fc = go.Figure(go.Scatter(x=razoes, y=pHc, line_color="#444", name="pH(CT/Na)"))
        fc.add_trace(go.Scatter(x=[s5["CT_molm3"] / 1000 / na5], y=[s5["pH"]], mode="markers", name="corrente 5",
                                marker=dict(size=13, color="#d62728", symbol="diamond")))
        for xv, tx in ((0.5, "CO₃²⁻ → HCO₃⁻"), (1.0, "HCO₃⁻ esgotado")):
            fc.add_vline(x=xv, line_dash="dot", annotation_text=tx)
        fc.update_layout(height=360, xaxis_type="log", xaxis_title="CT / Na⁺ (mol/mol) — grau de carbonatação", yaxis_title="pH",
                         title="Como NaOH e CO₂ deslocam o equilíbrio", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fc)
    st.caption(f"Alcalinidade da corrente 5 = {s5['alcalinidade_eq_m3']:.4g} eq/m³; β no pH da corrente 5 = {s5['tampao_mol_m3_pH']:.4g} mol/m³ por pH. "
               "Com CT₅ ≪ Na⁺ o pH₅ fica ≈ pH da NaOH (sem tamponamento por carbonato); só com CT/Na ≳ 0,5 surge o patamar carbonato/bicarbonato.")

# ------------------------------- Painel 3 ----------------------------------- #
with t3:
    a, b, c, d = st.columns(4)
    a.metric("HCl (corrente 6)", f"{m1['nHCl_mol_s'] * 1e3:.4g} mmol/s")
    b.metric("Vazão mássica de HCl", f"{m1['mHCl_g_s']:.4g} g/s", f"{m1['mHCl_kg_h']:.4g} kg/h", delta_color="off")
    c.metric("Vazão da corrente 6", f"{m1['Q6_L_h']:.4g} L/h", f"diluição {m1['diluicao_pct']:.2f}%", delta_color="off")
    d.metric("HCl / CO₂ captado", f"{m1['HCl_por_CO2_captado']:.4g} mol/mol")
    a, b, c, d = st.columns(4)
    a.metric("pH da corrente 7", f"{m1['pH7']:.3f}", f"alvo {pH_tgt:.3f}", delta_color="off")
    b.metric("α₀  [H₂CO₃*]", f"{m1['alfa0_7'] * 100:.3f} %")
    c.metric("α₁  [HCO₃⁻]", f"{m1['alfa1_7'] * 100:.3f} %")
    d.metric("α₂  [CO₃²⁻]", f"{m1['alfa2_7'] * 100:.4f} %")
    st.caption("O HCl é o MENOR n_HCl que fecha o balanço de carga da corrente 7 (com a diluição da corrente 6) com α₀ ≥ critério — "
               "obtido por busca de raiz sobre a especiação completa, não por razão estequiométrica fixa.")
    cA, cB = st.columns(2)
    with cA:
        xs = np.linspace(0, max(m1["HCl_por_L_corr5_mol"], 1e-9) * 1.25, 60)
        sp = [especiar(s5["Na_molL"] / (1 + x_ / c_HCl), (x_ / c_HCl) * c_HCl / (1 + x_ / c_HCl), s5["CT_molm3"] / 1000 / (1 + x_ / c_HCl), T_C, atividade)
              for x_ in xs]
        fa = make_subplots(specs=[[{"secondary_y": True}]])
        for k, nm, col in (("a0", "α₀", "#1f77b4"), ("a1", "α₁", "#ff7f0e"), ("a2", "α₂", "#2ca02c")):
            fa.add_trace(go.Scatter(x=xs * 1000, y=[s[k] for s in sp], name=nm, line_color=col), secondary_y=False)
        fa.add_trace(go.Scatter(x=xs * 1000, y=[s["pH"] for s in sp], name="pH", line=dict(color="#d62728", dash="dot")), secondary_y=True)
        fa.add_vline(x=m1["HCl_por_L_corr5_mol"] * 1000, line_dash="dash", annotation_text="HCl mínimo")
        fa.update_layout(height=380, title="Titulação da corrente 5 com HCl", legend=dict(orientation="h", y=-0.25))
        fa.update_xaxes(title_text="HCl adicionado (mmol por L de corrente 5)")
        fa.update_yaxes(title_text="fração", secondary_y=False); fa.update_yaxes(title_text="pH", secondary_y=True)
        st.plotly_chart(fa)
    with cB:
        cs = np.logspace(-1, np.log10(12), 25)
        mm = [m1_acidificar(s5["pH"], s5["CT_molm3"], base.Ql, alvo, c_, T_C, atividade, na5_molL=s5["Na_molL"]) for c_ in cs]
        fq = make_subplots(specs=[[{"secondary_y": True}]])
        fq.add_trace(go.Scatter(x=cs, y=[q["Q6_L_h"] for q in mm], name="Q6 (L/h)", line_color="#1f77b4"), secondary_y=False)
        fq.add_trace(go.Scatter(x=cs, y=[q["diluicao_pct"] for q in mm], name="diluição (%)", line=dict(color="#d62728", dash="dot")), secondary_y=True)
        fq.add_hline(y=dil_max, line_dash="dash", line_color="#d62728", secondary_y=True, annotation_text="limite de diluição")
        fq.update_xaxes(type="log", title_text="[HCl] na corrente 6 (mol/L)")
        fq.update_yaxes(type="log", title_text="Q6 (L/h)", secondary_y=False); fq.update_yaxes(type="log", title_text="Q6/Q5 (%)", secondary_y=True)
        fq.update_layout(height=380, title="Concentração do HCl × vazão e diluição", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(fq)
    st.caption(f"n_HCl praticamente não depende de [HCl] (varia {abs(mm[0]['nHCl_mol_s'] / mm[-1]['nHCl_mol_s'] - 1) * 100:.3f}% entre 0,1 e 12 mol/L); "
               "só a vazão volumétrica e a diluição mudam.")

# ------------------------------- Painel 4 ----------------------------------- #
with t4:
    st.info("**Três quantidades distintas.** (1) CO₂ dissolvido na corrente 7; (2) CO₂ potencialmente liberável = limite do equilíbrio "
            "líquido–gás (calculado aqui); (3) CO₂ efetivamente recuperado = depende da transferência de massa em C2 — **não modelado**.")
    st.markdown(f"**Hipótese do modelo selecionado:** " + ("equilíbrio com um *reservatório gasoso infinito* de composição fixa (a fase gasosa não muda ao receber CO₂)."
                if fin is None else "equilíbrio em *um estágio* com balanço de CO₂ nas duas fases (a composição do gás muda ao receber CO₂)."))
    cmain = fin if fin is not None else rec_sel
    a, b, c, d = st.columns(4)
    a.metric("CO₂ dissolvido (corrente 7)", f"{cmain['dissolvido_mol_s'] * 1e6:.3f} µmol/s", f"{m1['CO2aq7_molm3']:.4g} mol/m³ de H₂CO₃*", delta_color="off")
    b.metric("Pressão parcial de equilíbrio", f"{rec_sel['P_eq_atm'] * 100:.3f} % (a 1 atm)", f"{rec_sel['P_eq_atm'] * 101.325:.3f} kPa", delta_color="off")
    c.metric("CO₂ liberável (equilíbrio)", f"{cmain['liberavel_mol_s'] * 1e6:.3f} µmol/s")
    d.metric("Recuperação potencial", f"{cmain['recuperacao_pct']:.2f} %")
    a, b, c = st.columns(3)
    a.metric("CO₂ remanescente no líquido", f"{cmain['remanescente_mol_s'] * 1e6:.3f} µmol/s", f"CT = {cmain['CT_eq_molm3']:.4g} mol/m³", delta_color="off")
    b.metric("pH final do líquido", "—" if np.isnan(cmain["pH_eq"]) else f"{cmain['pH_eq']:.3f}", f"corrente 7: {m1['pH7']:.3f}", delta_color="off")
    c.metric("CO₂ no gás de saída" if fin else "Solubilidade no gás escolhido",
             f"{fin['y_gas_saida'] * 100:.3f} %" if fin else f"{rec_sel['Csat_molm3']:.4g} mol/m³")
    tab = pd.DataFrame([{"Gás": k, "y CO₂ (%)": v["y_gas"] * 100, "Solubilidade (mol/m³)": v["Csat_molm3"],
                         "Liberável (µmol/s)": v["liberavel_mol_s"] * 1e6, "Remanescente (µmol/s)": v["remanescente_mol_s"] * 1e6,
                         "Recuperação potencial (%)": v["recuperacao_pct"], "pH final": v["pH_eq"]} for k, v in rec.items()])
    st.markdown("**Cenários de contato (reservatório infinito, mesma pressão e temperatura)**")
    st.dataframe(tab.style.format({"y CO₂ (%)": "{:.3g}", "Solubilidade (mol/m³)": "{:.4g}", "Liberável (µmol/s)": "{:.4g}",
                                   "Remanescente (µmol/s)": "{:.4g}", "Recuperação potencial (%)": "{:.2f}", "pH final": "{:.3f}"}), hide_index=True)
    cA, cB = st.columns(2)
    with cA:
        Gs = np.logspace(-7, 0, 40)
        fr = [recuperacao_gas_finito(m1, g, y_gas, P_rec, T_C, atividade) for g in Gs]
        ff = make_subplots(specs=[[{"secondary_y": True}]])
        ff.add_trace(go.Scatter(x=Gs * 1e3, y=[r_["recuperacao_pct"] for r_ in fr], name="recuperação (%)", line_color="#1f77b4"), secondary_y=False)
        ff.add_trace(go.Scatter(x=Gs * 1e3, y=[r_["y_gas_saida"] * 100 for r_ in fr], name="CO₂ no gás de saída (%)", line=dict(color="#d62728", dash="dot")), secondary_y=True)
        ff.update_xaxes(type="log", title_text="vazão do gás de contato (mmol/s)")
        ff.update_yaxes(title_text="recuperação potencial (%)", secondary_y=False); ff.update_yaxes(title_text="y CO₂ saída (%)", secondary_y=True)
        ff.update_layout(height=380, title="Gás finito: quanto gás é preciso?", legend=dict(orientation="h", y=-0.25))
        st.plotly_chart(ff)
    with cB:
        Ts = np.linspace(5, 70, 27)
        rt = [recuperacao_reservatorio(m1, y_gas, P_rec, t_, atividade) for t_ in Ts]
        fT = go.Figure(go.Scatter(x=Ts, y=[r_["recuperacao_pct"] for r_ in rt], line_color="#2ca02c"))
        fT.update_layout(height=380, xaxis_title="temperatura do contato (°C) — composição da corrente 7 fixa",
                         yaxis_title="recuperação potencial (%)", title="Efeito de aquecer a corrente 7 (reservatório)")
        st.plotly_chart(fT)

# ------------------------------- Painel 5 ----------------------------------- #
with t5:
    st.markdown("Compare condições variando o **CO₂ na alimentação** e a **NaOH (pH da corrente 4)**. Os demais parâmetros vêm da barra lateral. "
                "A seleção usa vários critérios — **não** apenas a maior recuperação.")
    ys = tuple(float(v) for v in st.multiselect("CO₂ na alimentação (%)", [2.0, 5.0, 10.0, 15.0, 23.31, 30.0, 40.0], [5.0, 10.0, 23.31, 40.0]))
    phs = tuple(float(v) for v in st.multiselect("pH da corrente 4", [9.0, 10.0, 11.0, 12.0, 13.0], [10.0, 11.0, 12.0, 13.0]))
    if ys and phs and st.button("Calcular cenários", type="primary") or st.session_state.get("grade_pronta"):
        st.session_state["grade_pronta"] = True
        df = grade(cfg, ys, phs)
        cA, cB = st.columns(2)
        capmin = cA.slider("Captura mínima exigida em C1 (%)", 0, 100, 80)
        pesos = {k: cB.slider(lbl, 0.0, 1.0, 1.0, 0.1) for k, lbl in (
            ("remocao_C1_pct", "peso: captura"), ("NaOH_por_CO2_mol_mol", "peso: menor NaOH/CO₂"),
            ("HCl_por_CO2_mol_mol", "peso: menor HCl/CO₂"), ("rec_selecionado_pct", "peso: recuperação"))}
        ok_ = df[df["remocao_C1_pct"] >= capmin].reset_index(drop=True)
        if ok_.empty:
            st.warning("Nenhum cenário atinge a captura mínima exigida.")
        elif sum(pesos.values()) == 0:
            st.warning("Defina ao menos um peso > 0.")
        else:
            ok_["pareto"] = pareto(ok_)
            ok_["nota"] = pontuacao(ok_, pesos)
            ok_ = ok_.sort_values("nota", ascending=False)
            cols = ["y_CO2_entrada_pct", "pH_corrente4", "remocao_C1_pct", "pH_corrente5", "NaOH_por_CO2_mol_mol", "HCl_mol_s",
                    "HCl_por_CO2_mol_mol", "alfa0_corrente7", "rec_selecionado_pct", "pareto", "nota"]
            st.dataframe(ok_[cols].rename(columns={"y_CO2_entrada_pct": "CO₂ entrada (%)", "pH_corrente4": "pH 4", "remocao_C1_pct": "captura (%)",
                                                   "pH_corrente5": "pH 5", "NaOH_por_CO2_mol_mol": "NaOH/CO₂", "HCl_mol_s": "HCl (mol/s)",
                                                   "HCl_por_CO2_mol_mol": "HCl/CO₂", "alfa0_corrente7": "α₀ (7)",
                                                   "rec_selecionado_pct": "recup. potencial (%)", "pareto": "não dominado"}).style.format(
                {"captura (%)": "{:.1f}", "pH 5": "{:.2f}", "NaOH/CO₂": "{:.3g}", "HCl (mol/s)": "{:.3e}", "HCl/CO₂": "{:.3g}",
                 "α₀ (7)": "{:.4f}", "recup. potencial (%)": "{:.1f}", "nota": "{:.2f}"}), hide_index=True)
            met = st.selectbox("Mapa de calor de", ["remocao_C1_pct", "HCl_mol_s", "HCl_por_CO2_mol_mol", "NaOH_por_CO2_mol_mol", "rec_selecionado_pct", "pH_corrente5"])
            pv = df.pivot(index="pH_corrente4", columns="y_CO2_entrada_pct", values=met)
            fh = go.Figure(go.Heatmap(z=pv.values, x=[str(c) for c in pv.columns], y=[str(i) for i in pv.index], colorscale="Viridis",
                                      colorbar_title=met, hovertemplate="CO₂ %{x}% · pH %{y}: %{z:.4g}<extra></extra>"))
            fh.update_layout(height=360, xaxis_title="CO₂ na alimentação (%)", yaxis_title="pH da corrente 4")
            st.plotly_chart(fh)
            st.caption("Específicos (por mol de CO₂ captado) importam mais que absolutos: menos NaOH absoluta sempre 'ganha', mas captura menos. "
                       "Em pH₄ alto o HCl/CO₂ explode porque só uma fração mínima da NaOH reage em C1.")

# ------------------------------- Painel 6 ----------------------------------- #
with t6:
    cons = verificar_conservacao(m1, fin)
    nomes = {"carbono_5_7": "Carbono 5 → 7 (mol/s)", "sodio_5_7": "Sódio 5 → 7 (mol/s)", "cloreto_HCl_7": "Cloreto: HCl → 7 (mol/s)",
             "eletroneutralidade_molL": "Eletroneutralidade da corrente 7 (mol/L)", "soma_alfas": "Σα − 1", "massa_vs_molar_g_s": "g/s − mol/s·M (g/s)",
             "pH7_consistente": "pH 7 recalculado − pH 7 (–)", "carbono_entre_fases": "Carbono líquido+gás (mol/s)",
             "henry_finito": "Henry no estágio (mol/L)", "carbono_gas": "Carbono na fase gasosa (mol/s)"}
    tv = pd.DataFrame({"Verificação": [nomes.get(k, k) for k in cons], "Resíduo": list(cons.values()),
                       "Status": ["OK" if abs(v) < 1e-9 else "REVISAR" for v in cons.values()]})
    st.dataframe(tv.style.format({"Resíduo": "{:.1e}"}), hide_index=True)
    st.markdown("**Efeito dos coeficientes de atividade e da temperatura neste cenário**")
    linhas = []
    for nm, kw in (("Ideal, T da barra lateral", dict(atividade=False)), ("Davies, T da barra lateral", dict(atividade=True)),
                   ("Ideal, 25 °C", dict(atividade=False, T_C=25.0)), ("Davies, 25 °C", dict(atividade=True, T_C=25.0))):
        c_ = dict(cfg, kw=dict(cfg["kw"], **kw)); r = rodar(c_)
        linhas.append({"Caso": nm, "pH 5": r["pH_corrente5"], "pH 7": r["pH_corrente7"], "HCl (mol/s)": r["HCl_mol_s"],
                       "α₀ (7)": r["alfa0_corrente7"], "I (7) mol/L": r["forca_ionica7_M"], "recup. potencial (%)": r["rec_selecionado_pct"]})
    st.dataframe(pd.DataFrame(linhas).style.format({"pH 5": "{:.3f}", "pH 7": "{:.3f}", "HCl (mol/s)": "{:.4e}", "α₀ (7)": "{:.4f}",
                                                    "I (7) mol/L": "{:.3f}", "recup. potencial (%)": "{:.2f}"}), hide_index=True)
    K1, K2, Kw = constantes(T_C)
    st.caption(f"Constantes a {T_C:g} °C: pK₁ = {-np.log10(K1):.3f}, pK₂ = {-np.log10(K2):.3f}, pKw = {-np.log10(Kw):.3f}, kH = {kH_T(T_C):.4f} mol/(L·atm). "
               "Correlações de pK (Plummer & Busenberg 1982) usadas como deslocamento em relação a 25 °C; kH por van't Hoff (2400 K). "
               "Precisão: resultados com 3–4 algarismos significativos; o modelo não justifica mais.")
