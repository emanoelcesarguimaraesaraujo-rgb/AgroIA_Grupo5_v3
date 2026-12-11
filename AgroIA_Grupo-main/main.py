"""Ponto de entrada demonstrativo do AgroIA — Grupo 5."""
from pathlib import Path
import sys
import numpy as np

PROJECT = Path(__file__).resolve().parent / "agroia_project"
sys.path.insert(0, str(PROJECT))
from dominio.assistente import AgroAssistente
from fundamentos.mlp_numpy import MLP

def main():
    print("\\n=== AgroIA | Grupo 5 ===")
    print("Diagnóstico educacional de folhas e assistente ao agricultor")
    assistente = AgroAssistente()
    while True:
        print("\\n1 - Pergunta ao assistente\\n2 - Orientação sobre fotos\\n3 - Simulação MLP climática\\n0 - Sair")
        op=input("Escolha: ").strip()
        if op=="1": print(assistente.responder_duvida(input("Digite sua dúvida: ")))
        elif op=="2":
            print("Use uma foto nítida da folha. A CNN precisa estar treinada antes de produzir uma classificação.")
            print("Não aplique defensivos com base apenas nesta demonstração.")
        elif op=="3":
            X=np.array([[.75,.70,.35],[.30,.55,.05],[.90,.775,.60],[.45,.625,.12]])
            y=np.array([[1.],[0.],[1.],[0.]])
            model=MLP(3,6,1,activation="relu",seed=42).fit(X,y,epochs=300,lr=.03)
            print("Probabilidades demonstrativas:",np.round(model.predict_proba(X).ravel(),3))
            print("Dados fictícios; não representam recomendação agronômica.")
        elif op=="0": break
        else: print("Opção inválida.")
if __name__=="__main__": main()
