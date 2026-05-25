from datasets import load_dataset 
from transformers import pipeline 

dataset = load_dataset("dair-ai/emotion", split="test")

amostras = dataset.select(range(1000))
textos = amostras["text"]
labels = amostras["label"]

emotions = {0: "sadness", 1:"joy", 2: "love", 3:"anger", 4:"fear", 5: "surprise"}

modelos = {
    "TinyBERT":  "AdamCodd/tinybert-emotion-balanced",
    "DistilBERT": "j-hartmann/emotion-english-distilroberta-base",
    "BERT-base":  "bhadresh-savani/bert-base-uncased-emotion"
}


teste = "I really enjoy being here"

for nome, model_id in modelos.items():
    try: 
        pipe = pipeline("text-classification", model=model_id, device=-1)
        resultado = pipe(teste)[0]
        print(f"[OK] {nome}: {resultado['label']} ({resultado['score']:.2%}) {labels}")

    
    except Exception as e:
        print(f"[ERRO] {nome}: {e}")
