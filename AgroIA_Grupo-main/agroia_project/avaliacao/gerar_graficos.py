from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

def grafico_csv(arquivo='experimentos/ativacoes.csv'):
 df=pd.read_csv(arquivo); Path('experimentos/graficos').mkdir(parents=True,exist_ok=True)
 ax=df.plot(x='ativacao',y='acuracia_validacao_sintetica',kind='bar',legend=False)
 ax.set_ylabel('Acurácia de validação'); ax.set_title('Ativações — dados climáticos sintéticos')
 plt.tight_layout(); plt.savefig('experimentos/graficos/ativacoes.png'); plt.close()
if __name__=='__main__': grafico_csv()
