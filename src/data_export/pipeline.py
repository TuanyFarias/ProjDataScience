import time, psutil, os
import pandas as pd
from transformers import pipeline
from codecarbon import EmissionsTracker
from sklearn.metrics import (accuracy_score, f1_score,
                               classification_report, confusion_matrix)
from .exportador import g_latencia, g_ram, g_acuracia, g_kwh

LABEL_MAP = {
    "sadness": 0, "joy": 1, "love": 2,
    "anger":   3, "fear": 4, "surprise": 5
}

emotions = {v: k for k, v in LABEL_MAP.items()}

def rodar_cenario(textos, labels_gabarito, device, cenario, modelo_nome, model_id, pue):
    pipe = pipeline("text-classification", model=model_id, device=device)

    processo   = psutil.Process(os.getpid())
    resultados = []
    preds_int  = []  
    acertos    = 0

    os.makedirs("./resultados", exist_ok=True)
    tracker = EmissionsTracker(output_dir="./resultados", log_level="error")
    tracker.start()

    for i, texto in enumerate(textos):

        ram_antes  = processo.memory_info().rss / 1024**2
        t0         = time.perf_counter()
        pred       = pipe(texto)[0] 
        if i < 5:
            print(f"raw pred: {pred}")            
        lat_ms     = (time.perf_counter() - t0) * 1000
        ram_depois = processo.memory_info().rss / 1024**2

        label_str = pred["label"].lower().strip()

        if label_str in LABEL_MAP:
            pred_int  = LABEL_MAP.get(label_str)
            preds_int.append(pred_int)
            acerto = 1 if pred_int == labels_gabarito[i] else 0
            acertos += acerto
            print(f"Existe!")

        else: 
            print(f"Label nao existe{label_str}") 
            pred_int = -1
            preds_int.append(pred_int) 
            acerto = 0


        g_latencia.labels(cenario=cenario, modelo=modelo_nome).set(lat_ms)
        g_ram.labels(cenario=cenario, modelo=modelo_nome).set(ram_depois - ram_antes)
        g_acuracia.labels(cenario=cenario, modelo=modelo_nome).set(acertos / (i+1))

        resultados.append({
            "cenario":      cenario,
            "modelo":       modelo_nome,
            "pue":          pue,
            "amostra_id":   i,
            "texto":        texto,            
            "emocao_pred":  label_str,       
            "emocao_real":  emotions.get(labels_gabarito[i], "?"),
            "acerto":       acerto,
            "score_conf":   pred["score"],   
            "latencia_ms":  lat_ms,
            "ram_delta_mb": ram_depois - ram_antes
        })

    kwh_bruto = tracker.stop()


    kwh_real  = kwh_bruto * pue
    co2       = kwh_real * 82   


    g_kwh.labels(cenario=cenario, modelo=modelo_nome).set(kwh_real)


    pares_validos = [
        (real, pred) for real, pred in zip(labels_gabarito, preds_int)
        if pred != -1
    ]
    y_real, y_pred = zip(*pares_validos)

    acuracia = accuracy_score(y_real, y_pred)
    f1 = f1_score(y_real, y_pred, average="macro", zero_division=0)
    relatorio = classification_report(
        y_real, y_pred,
        labels=list(range(len(LABEL_MAP))),
        target_names=list(LABEL_MAP.keys()),
        zero_division=0
    )


    df_temp = pd.DataFrame({"emocao_pred": [r["emocao_pred"] for r in resultados]})
    dist_emocoes = (df_temp["emocao_pred"].value_counts(normalize=True) * 100).round(1)

    print(f"  Acurácia:  {acuracia:.1%}")
    print(f"  F1 macro:  {f1:.3f}")
    print(f"  kWh real:  {kwh_real:.6f} kWh (PUE {pue})")
    print(f"  CO2:       {co2:.4f} g")
    print(f"\n  Distribuição de emoções previstas:")
    for emocao, pct in dist_emocoes.items():
        print(f"    {emocao:10s}: {pct}%")
    print(f"\n  Relatório por emoção:\n{relatorio}")

    return {
        "resultados":    resultados,
        "kwh_real":      kwh_real,
        "co2":           co2,
        "acuracia":      acuracia,
        "f1":            f1,
        "relatorio":     relatorio,
        "dist_emocoes":  dist_emocoes.to_dict(),
        "preds_int":     preds_int
    }

