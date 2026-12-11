import csv
from treino.treinar import treinar_mlp_clima
from pathlib import Path

def main():
 Path('experimentos').mkdir(exist_ok=True)
 with open('experimentos/ativacoes.csv','w',newline='',encoding='utf-8') as f:
  w=csv.writer(f); w.writerow(['ativacao','acuracia_validacao_sintetica','loss_final'])
  for a in ['sigmoid','tanh','relu']:
   m,acc=treinar_mlp_clima(a,500); w.writerow([a,acc,m.loss_history[-1]])
 print('Salvo em experimentos/ativacoes.csv. Dados sintéticos; não confundir com PlantVillage.')
if __name__=='__main__': main()
