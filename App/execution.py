from datasets import load_dataset
from src.data_export.pipeline import rodar_cenario
from src.data_export.save import salvar_resultado
import pandas as pd
import zipfile
import os

# ---- CONFIGURAÇÃO INICIAL DO DATASET ----
dataset = load_dataset("dair-ai/emotion", split="test")
amostras = dataset.select(range(1000))
textos = amostras["text"]
labels = amostras["label"]

MODELOS = {
    "TinyBERT":   "AdamCodd/tinybert-emotion-balanced",
    "DistilBERT": "bhadresh-savani/distilbert-base-uncased-emotion",
    "BERT-base":  "bhadresh-savani/bert-base-uncased-emotion"
}

# =====================================================================
# CENÁRIO A: Execução local na borda (Edge)
# =====================================================================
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


# =====================================================================
# CENÁRIO B: Extração dos resultados reais medidos no Colab
# =====================================================================
zip_path = "resultados_cloud.zip"

print("\n--- Processando Dados Nuvem (Colab) ---")
if os.path.exists(zip_path):
    print(f"Extraindo {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        # Extrai os arquivos na estrutura correta (direto para /resultados)
        zip_ref.extractall(".") 
    print("Extração concluída com sucesso!")
else:
    print(f"\n[AVISO] O arquivo '{zip_path}' não foi encontrado.")
    print("Certifique-se de colocar o zip do Colab na mesma pasta deste script.")

input("\nCenário B (Dados do Colab) carregado. Enter para gerar o Cenário C...")


# =====================================================================
# CENÁRIO C: Projeção matemática baseada no Cenário B
# =====================================================================
for nome in MODELOS.keys():
    # Lê o CSV que veio diretamente do zip extraído do Colab
    df_B = pd.read_csv(f"resultados/B_Cloud_ef_{nome}.csv")
    
    df_C = df_B.copy()
    df_C["cenario"]        = "C_Cloud_med"
    df_C["pue"]            = 1.5
    
    # Remove o PUE do Colab (1.1) para isolar a energia bruta do hardware
    kwh_bruto              = df_B["kwh_real_total"].iloc[0] / 1.1
    
    # Aplica o novo PUE de 1.5 e a intensidade de carbono de 82g
    df_C["kwh_real_total"] = kwh_bruto * 1.5
    df_C["co2_gramas"]     = df_C["kwh_real_total"] * 82
    
    df_C.to_csv(f"resultados/C_Cloud_med_{nome}.csv", index=False)
    print(f"  Cenário C gerado para {nome}")

print("\nTodos os cenários concluídos. 9 CSVs gerados em resultados/")