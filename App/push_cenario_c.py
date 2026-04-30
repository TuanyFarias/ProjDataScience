import pandas as pd
import time
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.data_export.exportador import g_latencia, g_ram, g_acuracia, g_kwh

PORTA_PROMETHEUS = 8000         
CENARIO          = "C_Cloud_med"
MODELOS          = ["TinyBERT", "DistilBERT", "BERT-base"]
PASTA_RESULTADOS = "../resultados"


INTERVALO_ENTRE_AMOSTRAS = 0.05
PAUSA_POS_MODELO = 5


def verificar_csvs():
    """Verifica se todos os CSVs do Cenário C existem antes de começar."""
    faltando = []
    for modelo in MODELOS:
        caminho = os.path.join(PASTA_RESULTADOS, f"{CENARIO}_{modelo}.csv")
        if not os.path.exists(caminho):
            faltando.append(caminho)
    if faltando:
        print("❌ CSVs do Cenário C não encontrados:")
        for f in faltando:
            print(f"   {f}")
        print("\n   Execute primeiro o execution.py para gerar os CSVs do Cenário C.")
        sys.exit(1)
    print("✅ Todos os CSVs do Cenário C encontrados.\n")


def push_modelo(modelo_nome: str):
    """Lê o CSV de um modelo e empurra as métricas amostra a amostra."""
    caminho = os.path.join(PASTA_RESULTADOS, f"{CENARIO}_{modelo_nome}.csv")
    df = pd.read_csv(caminho)

    n = len(df)
    acertos_acum = 0

    print(f"  📤 Enviando {n} amostras de {modelo_nome}...")

    for i, row in df.iterrows():
        acertos_acum += int(row["acerto"])
        acuracia_acum = acertos_acum / (i + 1)


        g_latencia.labels(cenario=CENARIO, modelo=modelo_nome).set(row["latencia_ms"])
        g_ram.labels(cenario=CENARIO, modelo=modelo_nome).set(row["ram_delta_mb"])
        g_acuracia.labels(cenario=CENARIO, modelo=modelo_nome).set(acuracia_acum)
        g_kwh.labels(cenario=CENARIO, modelo=modelo_nome).set(row["kwh_real_total"])

        if INTERVALO_ENTRE_AMOSTRAS > 0:
            time.sleep(INTERVALO_ENTRE_AMOSTRAS)


    print(f"  ⏳ Aguardando {PAUSA_POS_MODELO}s para o Grafana capturar estado final...")
    time.sleep(PAUSA_POS_MODELO)

    acuracia_final = df["acerto"].mean()
    kwh_final      = df["kwh_real_total"].iloc[0]
    co2_final      = df["co2_gramas"].iloc[0]
    lat_media      = df["latencia_ms"].mean()

    print(f"  ✅ {modelo_nome} concluído:")
    print(f"     Acurácia : {acuracia_final:.1%}")
    print(f"     kWh real : {kwh_final:.6f} kWh  (PUE 1.5)")
    print(f"     CO₂      : {co2_final:.4f} g")
    print(f"     Lat. média: {lat_media:.1f} ms\n")


def main():
    print("=" * 60)
    print(" Push Cenário C → Grafana")
    print("=" * 60)
    print(f" Porta Prometheus : {PORTA_PROMETHEUS}")
    print(f" Cenário          : {CENARIO}  (PUE 1.5)")
    print(f" Modelos          : {', '.join(MODELOS)}")
    print(f" Intervalo amostras: {INTERVALO_ENTRE_AMOSTRAS}s")
    print("=" * 60 + "\n")

    verificar_csvs()

    try:
        print(f"🚀 Servidor Prometheus ativo em http://localhost:{PORTA_PROMETHEUS}/metrics\n")
    except OSError:
        print(f"⚠️  Porta {PORTA_PROMETHEUS} já está em uso.")
        print("   Se execution.py estiver rodando, encerre-o antes de usar este script.")
        sys.exit(1)

    for modelo in MODELOS:
        print(f"▶ Modelo: {modelo}")
        push_modelo(modelo)

    print("=" * 60)
    print(" 🎉 Cenário C enviado ao Grafana com sucesso!")
    print("    Tire o print do dashboard agora.")
    print("    Pressione Ctrl+C para encerrar o servidor Prometheus.")
    print("=" * 60)

    # Mantém o servidor vivo para o Grafana continuar lendo
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n🛑 Servidor encerrado.")


if __name__ == "__main__":
    main()
