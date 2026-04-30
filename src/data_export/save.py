import pandas as pd
import json, os

def salvar_resultado(saida, cenario, modelo_nome):
    """
    Recebe o dicionário retornado por rodar_cenario()
    e salva dois arquivos:
    1. CSV com cada amostra individual (para análise estatística)
    2. JSON com resumo de métricas (acurácia, F1, distribuição)
    """
    os.makedirs("resultados", exist_ok=True)

    # CSV: uma linha por amostra — usado nos testes estatísticos
    df = pd.DataFrame(saida["resultados"])
    df["kwh_real_total"] = saida["kwh_real"]
    df["co2_gramas"]     = saida["co2"]
    nome_csv = f"resultados/{cenario}_{modelo_nome}.csv"
    df.to_csv(nome_csv, index=False)

    # JSON: resumo de métricas — usado direto no texto do artigo
    resumo = {
        "cenario":       cenario,
        "modelo":        modelo_nome,
        "pue":           saida["resultados"][0]["pue"],
        "acuracia":      round(saida["acuracia"], 4),
        "f1_macro":      round(saida["f1"], 4),
        "kwh_real":      round(saida["kwh_real"], 8),
        "co2_gramas":    round(saida["co2"], 6),
        "dist_emocoes":  saida["dist_emocoes"]
    }
    nome_json = f"resultados/{cenario}_{modelo_nome}_resumo.json"
    with open(nome_json, "w") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print(f"  Salvo: {nome_csv}")
    print(f"  Salvo: {nome_json}")