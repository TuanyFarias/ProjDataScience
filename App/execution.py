from datasets import load_dataset
from src. data_export.pipeline import rodar_cenario
from src.data_export.save import salvar_resultado
import pandas as pd

dataset = load_dataset("dair-ai/emotion", split="test")
amostras = dataset.select(range(300))
textos = amostras["text"]
labels = amostras["label"]


MODELOS = {
    "TinyBERT":   "AdamCodd/tinybert-emotion-balanced",
    "DistilBERT": "j-hartmann/emotion-english-distilroberta-base",
    "BERT-base":  "bhadresh-savani/bert-base-uncased-emotion"
}


for nome, model_id in MODELOS.items():
    saida = rodar_cenario(
        textos=textos, labels_gabarito=labels,
        device=-1,            
        cenario="A_Edge",
        modelo_nome=nome,
        model_id=model_id,
        pue=1.0               
    )
    salvar_resultado(saida, "A_Edge", nome)

input("\nCenário A concluído. Tire print do Grafana. Enter para continuar...")


for nome, model_id in MODELOS.items():
    saida = rodar_cenario(
        textos=textos, labels_gabarito=labels,
        device=-1,             
        cenario="B_Cloud_ef",
        modelo_nome=nome,
        model_id=model_id,
        pue=1.1               
    )
    salvar_resultado(saida, "B_Cloud_ef", nome)

input("\nCenário B concluído. Tire print do Grafana. Enter para continuar...")


for nome in MODELOS.keys():
    df_B = pd.read_csv(f"resultados/B_Cloud_ef_{nome}.csv")
    df_C = df_B.copy()
    df_C["cenario"]        = "C_Cloud_med"
    df_C["pue"]            = 1.5
    kwh_bruto              = df_B["kwh_real_total"].iloc[0] / 1.1
    df_C["kwh_real_total"] = kwh_bruto * 1.5
    df_C["co2_gramas"]     = df_C["kwh_real_total"] * 82
    df_C.to_csv(f"resultados/C_Cloud_med_{nome}.csv", index=False)
    print(f"  Cenário C gerado para {nome}")

print("\nTodos os cenários concluídos. 9 CSVs gerados em resultados/")