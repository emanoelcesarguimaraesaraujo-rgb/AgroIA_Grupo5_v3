"""Gera resultados.csv com experimentos NumPy (dados sintéticos).
Uso, na raiz: python -m agroia_project.experimentos.executar_fundamentos"""
import csv, time
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from ..avaliacao.metricas import avaliar
from ..fundamentos.perceptron_numpy import Perceptron
from ..treino.treinar import dados_climaticos_sinteticos, treinar_mlp_clima

def main():
    X, y = dados_climaticos_sinteticos()
    # treino igual ao de treinar_mlp_clima; teste sintético separado (seed 123)
    Xtr, _, ytr, _ = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    Xv, yv = dados_climaticos_sinteticos(300, seed=123)
    linhas = []
    def registrar(nome, pred, inicio, params):
        m = avaliar(yv.ravel(), np.asarray(pred).ravel())
        linhas.append(["clima", nome, "teste", round(float(np.mean(np.asarray(pred).ravel() == yv.ravel())), 4),
                       round(m["precision_macro"], 4), round(m["recall_macro"], 4), round(m["f1_macro"], 4),
                       round(time.time() - inicio, 3), params, "dados sinteticos"])
    t = time.time()
    p = Perceptron(3, lr=.1, epochs=100).fit(Xtr, ytr.ravel())
    registrar("perceptron", p.predict(Xv) if hasattr(p, "predict") else p.forward(Xv), t, 4)
    for a in ("sigmoid", "tanh", "relu"):
        t = time.time()
        modelo, _ = treinar_mlp_clima(a)
        registrar(f"mlp_{a}", modelo.predict(Xv), t, 3*12+12+12+1)
    destino = Path(__file__).with_name("resultados.csv")
    with destino.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow("experimento,modelo,split,acuracia,precision_macro,recall_macro,f1_macro,tempo_segundos,parametros,observacoes".split(","))
        w.writerows(linhas)
    print(destino.read_text(encoding="utf-8"))

if __name__ == "__main__":
    main()
