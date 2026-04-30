import os
import glob
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import kruskal, mannwhitneyu, shapiro
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Configuração inicial 

os.makedirs("figuras", exist_ok=True)

emotions = ["sadness", "joy", "love", "anger", "fear", "surprise"]
PUE_MAP = {
    "A_Edge": 1.0,
    "B_Cloud_ef": 1.1,
    "C_Cloud_med": 1.5,
}

LABEL_MAP = {e: i for i, e in enumerate(emotions)}


CORES_CENARIO = {
    "A_Edge":       "#639922",  
    "B_Cloud_ef":   "#378ADD",  #
    "C_Cloud_med":  "#BA7517",  #
}


CORES_MODELO = {
    "TinyBERT":   "#639922",
    "DistilBERT": "#378ADD",
    "BERT-base":  "#BA7517",
}

print("=" * 60)
print("ANÁLISE COMPLETA — ML TRADE-OFF")
print("=" * 60)


# Carregar e consolidar os CSVs 

print("\n[1/6] Carregando CSVs...")
pasta_resultado = ("../resultados")
arquivos = glob.glob("../resultados/*.csv")

if not arquivos:
    print("ERRO: Nenhum CSV encontrado em resultados/")
    print("Rode primeiro o rodar_tudo.py para gerar os dados.")
    exit(1)


df = pd.concat(
    [pd.read_csv(f) for f in arquivos],
    ignore_index=True
)

print(f"  {len(arquivos)} arquivos carregados")
print(f"  {len(df)} linhas no total")
print(f"  Cenários: {df['cenario'].unique().tolist()}")
print(f"  Modelos:  {df['modelo'].unique().tolist()}")


# Tabela mestra

print("\n[2/6] Gerando tabela mestra...")

tabela = df.groupby(["modelo", "cenario"]).agg(
    acuracia     = ("acerto",          "mean"),   # proporção de acertos (0–1)
    lat_media    = ("latencia_ms",     "mean"),   # latência média em ms
    lat_std      = ("latencia_ms",     "std"),    # desvio padrão da latência
    lat_min      = ("latencia_ms",     "min"),    # latência mínima
    lat_max      = ("latencia_ms",     "max"),    # latência máxima
    ram_media    = ("ram_delta_mb",    "mean"),   # RAM média em MB
    kwh          = ("kwh_real_total",  "first"),  # kWh real com PUE (mesmo por cenário)
    co2          = ("co2_gramas",      "first"),  # CO2 em gramas
    n_amostras   = ("acerto",          "count"),  # total de amostras
).reset_index()


f1_scores = []
for _, row in tabela.iterrows():
    subset = df[(df.modelo == row["modelo"]) & (df.cenario == row["cenario"])]

    y_pred = subset["emocao_pred"].map(LABEL_MAP).fillna(-1).astype(int)
    y_real = subset["emocao_real"].map(LABEL_MAP).fillna(-1).astype(int)
    f1 = f1_score(y_real, y_pred, average="macro", zero_division=0)
    f1_scores.append(round(f1, 4))

tabela["f1_macro"] = f1_scores


tabela_display = tabela.copy()
tabela_display["acuracia"] = (tabela_display["acuracia"] * 100).round(1).astype(str) + "%"
tabela_display["lat_media"] = tabela_display["lat_media"].round(1).astype(str) + " ms"
tabela_display["kwh"]       = tabela_display["kwh"].round(8)
tabela_display["co2"]       = tabela_display["co2"].round(4)

print("\n  === TABELA MESTRA (9 combinações) ===")
print(tabela_display[[
    "modelo", "cenario", "acuracia", "f1_macro",
    "lat_media", "lat_std", "ram_media", "kwh", "co2"
]].to_string(index=False))


tabela.to_csv(f"{pasta_resultado}/tabela_mestra.csv", index=False)
print("\n  Salvo: resultados/resumos/tabela_mestra.csv")


# Estatística
print("\n[3/6] Testes estatísticos...")

df = df.dropna(subset=["modelo", "cenario", "latencia_ms"])

resultados_stat = {}


print("\n  --- Shapiro-Wilk (normalidade das latências) ---")
for cenario in df["cenario"].unique():
    for modelo in df["modelo"].unique():
        subset = df[(df.cenario == cenario) & (df.modelo == modelo)]["latencia_ms"]
        if len(subset) >= 3:
            stat, p = shapiro(subset[:50])  
            normal = "normal" if p >= 0.05 else "não normal"
            print(f"  {modelo} | {cenario}: p={p:.4f} ({normal})")


print("\n  --- Kruskal-Wallis (latência entre modelos por cenário) ---")
for cenario in df["cenario"].dropna().unique():
    grupos = []

    for m in ["TinyBERT", "DistilBERT", "BERT-base"]:
        subset = df[
            (df.modelo == m) & (df.cenario == cenario)
        ]["latencia_ms"].dropna()

        if len(subset) > 0:
            grupos.append(subset.values)

    if len(grupos) >= 2:
        stat, p = kruskal(*grupos)
        sig = "SIGNIFICANTE" if p < 0.05 else "não significante"
        print(f"  {cenario}: H={stat:.2f}, p={p:.4f} → {sig}")


print("\n  --- Mann-Whitney (latência: Edge vs Cloud por modelo) ---")
for modelo in df["modelo"].unique():
    edge  = df[(df.modelo == modelo) & (df.cenario == "A_Edge")]["latencia_ms"]
    cloud = df[(df.modelo == modelo) & (df.cenario == "B_Cloud_ef")]["latencia_ms"]
    if len(edge) > 0 and len(cloud) > 0:
        stat, p = mannwhitneyu(edge, cloud, alternative="two-sided")
        sig = "SIGNIFICANTE" if p < 0.05 else "não significante"
        print(f"  {modelo} | Edge vs Cloud ef: p={p:.4f} → {sig}")
        resultados_stat[f"mw_{modelo}_A_vs_B"] = {"U": round(stat, 2), "p": round(p, 4)}


print("\n  --- Correlação de Spearman (acurácia × kWh) ---")
corr, p_corr = stats.spearmanr(tabela["acuracia"], tabela["kwh"])
print(f"  rho={corr:.3f}, p={p_corr:.4f}")
resultados_stat["spearman_acuracia_kwh"] = {"rho": round(corr, 3), "p": round(p_corr, 4)}


with open("../resultados/testes_estatisticos.json", "w") as f:
    json.dump(resultados_stat, f, indent=2, ensure_ascii=False)
print("\n  Salvo: resultados/resumos/testes_estatisticos.json")



print("\n[4/6] Gerando gráficos...")


plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "font.size":        11,
})


fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=False)
fig.suptitle("Distribuição de latência por cenário", fontsize=13, fontweight="normal")

for ax, cenario in zip(axes, ["A_Edge", "B_Cloud_ef", "C_Cloud_med"]):
    dados = [
        df[(df.modelo == m) & (df.cenario == cenario)]["latencia_ms"].values
        for m in ["TinyBERT", "DistilBERT", "BERT-base"]
    ]
    bp = ax.boxplot(dados, labels=["TinyBERT", "DistilBERT", "BERT-base"],
                    patch_artist=True, medianprops={"color": "black", "linewidth": 1.5})

    for patch in bp["boxes"]:
        patch.set_facecolor(CORES_CENARIO[cenario])
        patch.set_alpha(0.7)
    ax.set_title(cenario.replace("_", " "), fontsize=11)
    ax.set_ylabel("Latência (ms)" if ax == axes[0] else "")
    ax.tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig("figuras/fig1_boxplot_latencia.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Salvo: figuras/fig1_boxplot_latencia.png")


fig, ax = plt.subplots(figsize=(12, 5))
modelos_ordem = ["TinyBERT", "DistilBERT", "BERT-base"]
cenarios_ordem = ["A_Edge", "B_Cloud_ef", "C_Cloud_med"]
x = np.arange(len(modelos_ordem))
largura = 0.25

for i, cenario in enumerate(cenarios_ordem):
    valores = [
        tabela[(tabela.modelo == m) & (tabela.cenario == cenario)]["kwh"].values[0]
        if len(tabela[(tabela.modelo == m) & (tabela.cenario == cenario)]) > 0 else 0
        for m in modelos_ordem
    ]

    valores_wh = [v * 1000 for v in valores]
    ax.bar(x + i * largura, valores_wh, largura,
           label=cenario.replace("_", " "),
           color=CORES_CENARIO[cenario], alpha=0.85)

ax.set_xticks(x + largura)
ax.set_xticklabels(modelos_ordem)
ax.set_ylabel("Consumo real com PUE (Wh)")
ax.set_title("Consumo energético real por modelo e cenário")
ax.legend()
plt.tight_layout()
plt.savefig("figuras/fig2_consumo_energetico.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Salvo: figuras/fig2_consumo_energetico.png")


fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Distribuição de emoções previstas — Cenário A (Edge)", fontsize=13)

for ax, modelo in zip(axes, modelos_ordem):
    subset = df[(df.modelo == modelo) & (df.cenario == "A_Edge")]
    if len(subset) > 0:
        # value_counts(normalize=True) retorna proporção de cada emoção
        dist = subset["emocao_pred"].value_counts(normalize=True)
        ax.pie(dist.values, labels=dist.index, autopct="%1.1f%%",
               startangle=90, textprops={"fontsize": 9})
        ax.set_title(modelo, fontsize=11)

plt.tight_layout()
plt.savefig("figuras/fig3_distribuicao_emotions.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Salvo: figuras/fig3_distribuicao_emotions.png")


fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Matrizes de confusão — Cenário A (Edge)", fontsize=13)

for ax, modelo in zip(axes, modelos_ordem):
    subset = df[(df.modelo == modelo) & (df.cenario == "A_Edge")]
    if len(subset) > 0:
        y_real = subset["emocao_real"].map(LABEL_MAP).fillna(-1).astype(int)
        y_pred = subset["emocao_pred"].map(LABEL_MAP).fillna(-1).astype(int)
        cm = confusion_matrix(y_real, y_pred, labels=list(range(6)))
        # heatmap: diagonal = acertos, fora da diagonal = erros
        sns.heatmap(cm, annot=True, fmt="d", ax=ax,
                    xticklabels=emotions, yticklabels=emotions,
                    cmap="Blues", cbar=False)
        ax.set_title(modelo, fontsize=11)
        ax.set_xlabel("Previsto")
        ax.set_ylabel("Real" if ax == axes[0] else "")
        ax.tick_params(axis="x", rotation=45)
        ax.tick_params(axis="y", rotation=0)

plt.tight_layout()
plt.savefig("figuras/fig4_matrizes_confusao.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Salvo: figuras/fig4_matrizes_confusao.png")


fig, ax = plt.subplots(figsize=(10, 6))

for _, row in tabela.iterrows():
    cor     = CORES_CENARIO.get(row["cenario"], "gray")
    tamanho = max(row["kwh"] * 5_000_000, 50)  # escala para visibilidade
    ax.scatter(row["lat_media"], row["acuracia"],
               s=tamanho, color=cor, alpha=0.75, edgecolors="white", linewidth=1.5)
    ax.annotate(
        row["modelo"],
        (row["lat_media"], row["acuracia"]),
        textcoords="offset points", xytext=(8, 4), fontsize=9
    )

# Legenda 
for cenario, cor in CORES_CENARIO.items():
    ax.scatter([], [], color=cor, s=80,
               label=cenario.replace("_", " "), alpha=0.85)

ax.set_xlabel("Latência média (ms)")
ax.set_ylabel("Acurácia")
ax.set_title("Trade-off: latência × acurácia × custo energético\n(tamanho da bolha = kWh real com PUE)")
ax.legend(title="Cenário")
plt.tight_layout()
plt.savefig("figuras/fig5_tradeoff_bolhas.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Salvo: figuras/fig5_tradeoff_bolhas.png")


# Varia PUE de 1.0 a 2.0 e mostra como o custo muda para cada modelo
fig, ax = plt.subplots(figsize=(10, 5))

pue_range = np.arange(1.0, 2.05, 0.1)  # de 1.0 a 2.0 em passos de 0.1

for modelo in modelos_ordem:
    row_b = tabela[(tabela.modelo == modelo) & (tabela.cenario == "B_Cloud_ef")]
    if len(row_b) > 0:
        kwh_bruto = row_b["kwh"].values[0] / 1.1  # remove o PUE 1.1 para obter bruto
        custos_cloud = [kwh_bruto * pue * 1000 for pue in pue_range]  
        ax.plot(pue_range, custos_cloud,
                color=CORES_MODELO[modelo], label=f"{modelo} (Cloud)",
                linewidth=2)

    # Custo do Edge é fixo (PUE = 1.0, não muda com o eixo X)
    row_a = tabela[(tabela.modelo == modelo) & (tabela.cenario == "A_Edge")]
    if len(row_a) > 0:
        custo_edge = row_a["kwh"].values[0] * 1000  
        ax.axhline(y=custo_edge,
                   color=CORES_MODELO[modelo], linestyle="--",
                   alpha=0.6, label=f"{modelo} (Edge)")

ax.set_xlabel("PUE do data center")
ax.set_ylabel("Custo energético real (Wh)")
ax.set_title("Sensibilidade ao PUE — ponto de cruzamento Edge vs Cloud")
ax.legend(fontsize=8, ncol=2)
ax.axvline(x=1.1, color="gray", linestyle=":", alpha=0.5, label="PUE B")
ax.axvline(x=1.5, color="gray", linestyle=":", alpha=0.5, label="PUE C")
plt.tight_layout()
plt.savefig("figuras/fig6_sensibilidade_pue.png", dpi=150, bbox_inches="tight")
plt.close()
print("  Salvo: figuras/fig6_sensibilidade_pue.png")


print("\n[5/6] Relatórios de classificação por emoção...")

for modelo in modelos_ordem:
    for cenario in cenarios_ordem:
        subset = df[(df.modelo == modelo) & (df.cenario == cenario)]
        if len(subset) == 0:
            continue
        y_real = subset["emocao_real"].map(LABEL_MAP).fillna(-1).astype(int)
        y_pred = subset["emocao_pred"].map(LABEL_MAP).fillna(-1).astype(int)

        mask = (y_real != -1) & (y_pred != -1)
        y_real = y_real[mask]
        y_pred = y_pred[mask]

        if len(y_real) == 0:
            print(f"  AVISO: sem dados válidos para {modelo} | {cenario}")
            continue

        relatorio = classification_report(
            y_real, y_pred,
            labels=list(range(6)),        # força exatamente as 6 classes
            target_names=emotions,
            zero_division=0
        )

        caminho = f"{pasta_resultado}/relatorio_{modelo}_{cenario}.txt"
        with open(caminho, "w", encoding="utf-8") as f:
            f.write(f"Modelo: {modelo} | Cenário: {cenario}\n")
            f.write(f"Amostras válidas: {len(y_real)}\n")
            f.write("=" * 50 + "\n")
            f.write(relatorio)

print("  Relatórios salvos em resultados/resumos/")


print("\n[6/6] Resumo final — números para o artigo...")

print("\n  === NÚMEROS PARA PREENCHER O RESUMO ===")

# Melhor modelo em acurácia
melhor_acuracia = tabela.loc[tabela["acuracia"].idxmax()]
print(f"\n  Maior acurácia: {melhor_acuracia['modelo']} no {melhor_acuracia['cenario']}")
print(f"    Acurácia: {melhor_acuracia['acuracia']*100:.1f}%")
print(f"    F1-macro: {melhor_acuracia['f1_macro']:.3f}")

# Menor custo energético
menor_custo = tabela.loc[tabela["kwh"].idxmin()]
print(f"\n  Menor custo energético: {menor_custo['modelo']} no {menor_custo['cenario']}")
print(f"    kWh real: {menor_custo['kwh']:.8f}")
print(f"    CO2: {menor_custo['co2']:.6f} g")

# Diferença percentual B vs C 
for modelo in modelos_ordem:
    row_b = tabela[(tabela.modelo == modelo) & (tabela.cenario == "B_Cloud_ef")]
    row_c = tabela[(tabela.modelo == modelo) & (tabela.cenario == "C_Cloud_med")]
    if len(row_b) > 0 and len(row_c) > 0:
        diff = (row_c["kwh"].values[0] - row_b["kwh"].values[0]) / row_b["kwh"].values[0] * 100
        print(f"\n  {modelo} — Cloud médio vs Cloud eficiente: +{diff:.1f}% de custo energético")

# Ponto de cruzamento Edge vs Cloud
print("\n  Análise de cruzamento (PUE crítico):")
for modelo in modelos_ordem:
    row_a = tabela[(tabela.modelo == modelo) & (tabela.cenario == "A_Edge")]
    row_b = tabela[(tabela.modelo == modelo) & (tabela.cenario == "B_Cloud_ef")]
    if len(row_a) > 0 and len(row_b) > 0:
        custo_edge  = row_a["kwh"].values[0]
        kwh_bruto_b = row_b["kwh"].values[0] / 1.1

        pue_critico = custo_edge / kwh_bruto_b if kwh_bruto_b > 0 else None
        if pue_critico:
            print(f"  {modelo}: PUE crítico ≈ {pue_critico:.2f}")
            print(f"    (acima desse PUE, Edge é mais eficiente que Cloud)")

print("\n=== EXTRAPOLAÇÃO DE ESCALA ===\n")


VOLUMES = {
    "Por hora (sistema médio)":     3_600,       # 1 req/segundo
    "Por dia (sistema médio)":      86_400,       # 1 req/segundo
    "Por mês (sistema médio)":      2_592_000,    # 1 req/segundo
    "Por dia (sistema grande)":     1_000_000,    # ~11 req/segundo
    "Por mês (sistema grande)":     30_000_000,   # ~11 req/segundo
}


for _, row in tabela.iterrows():
    custo_por_amostra_kwh = row["kwh"] / 1000  # kWh por inferência individual
    custo_por_amostra_wh  = custo_por_amostra_kwh * 1000
    co2_por_amostra_g     = custo_por_amostra_kwh * 82

    print(f"{'='*55}")
    print(f"Modelo: {row['modelo']} | Cenário: {row['cenario']} | PUE: {PUE_MAP.get(row['cenario'], "N/A")}")
    print(f"  Custo por inferência: {custo_por_amostra_wh:.6f} Wh | {co2_por_amostra_g*1000:.4f} mgCO₂")
    print()

    for descricao, volume in VOLUMES.items():
        kwh_total  = custo_por_amostra_kwh * volume
        wh_total   = kwh_total * 1000
        co2_gramas = kwh_total * 82
        co2_kg     = co2_gramas / 1000
        # Custo financeiro — R$ 0,90/kWh (tarifa industrial Brasil 2024)
        custo_brl  = kwh_total * 0.90

        print(f"  {descricao}:")
        print(f"    {volume:>12,} inferências → {wh_total:.3f} Wh | "
              f"CO₂: {co2_gramas:.2f}g | R$ {custo_brl:.4f}")
    print()


busca_google_wh = 0.3
for _, row in tabela.iterrows():
    equivalente = (row["kwh"] * 1000 * 1_000_000) / busca_google_wh
    print(f"{row['modelo']} | {row['cenario']}: "
          f"equivale a {equivalente:.0f} buscas no Google por 1M de inferências")
    
# Mostra o impacto real de escolher um DC ineficiente
for modelo in tabela["modelo"].unique():
    b = tabela[(tabela.modelo == modelo) & (tabela.cenario == "B_Cloud_ef")]["co2"].values[0]
    c = tabela[(tabela.modelo == modelo) & (tabela.cenario == "C_Cloud_med")]["co2"].values[0]
    diff_pct = (c - b) / b * 100
    diff_g   = c - b
    print(f"{modelo}: DC ineficiente gera +{diff_pct:.1f}% de CO₂ "
          f"(+{diff_g:.4f}g por 1000 inferências)")


vol_anual = 1_000_000 * 365
for _, row in tabela.iterrows():
    kwh_anual  = (row["kwh"] / 1000) * vol_anual
    co2_kg     = kwh_anual * 82 / 1000
    custo_brl  = kwh_anual * 0.90
    print(f"{row['modelo']} | {row['cenario']}:")
    print(f"  Anual: {kwh_anual:.2f} kWh | "
          f"CO₂: {co2_kg:.2f} kg | R$ {custo_brl:.2f}")

print("\n" + "=" * 60)
print("ANÁLISE CONCLUÍDA")
print("Figuras salvas em: figuras/")
print("Resumos salvos em: resultados/resumos/")
print("=" * 60)