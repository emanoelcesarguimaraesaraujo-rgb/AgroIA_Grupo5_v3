from pathlib import Path
import json,random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from ..dominio.faq import FAQ
from ..modelos.texto import Tokenizador
from ..modelos.rnn import construir_lstm
from ..modelos.transformer import construir_transformer
from .sementes import fixar_semente

TEMPLATES={
'praga':['A folha apresenta {sinal}, como identificar?','Encontrei {sinal} na plantação, o que faço?','Minha cultura está com {sinal}, pode ser doença?'],
'irrigacao':['Qual a frequência de {acao} nesta fase?','O solo está {estado}, devo {acao}?','Como ajustar a água quando o clima está quente?'],
'adubacao':['Qual o momento adequado para {acao}?','Como saber se falta {nutriente} na lavoura?','Preciso corrigir a adubação do cultivo.'],
'clima':['A previsão indica {clima}, isso afeta a lavoura?','Como o {clima} influencia as folhas?','O tempo mudou, como monitorar a plantação?'],
'comercializacao':['Onde posso {venda} minha produção?','Como encontrar {canal} para vender a colheita?','Quais opções existem para comercializar a safra?']}
VALS={'sinal':['manchas escuras','pontos amarelos','mofo branco'],'acao':['irrigar','regar','adubar'],'estado':['seco','encharcado','úmido'],'nutriente':['nitrogênio','potássio','fósforo'],'clima':['chuva forte','calor intenso','umidade elevada'],'venda':['vender','comercializar'],'canal':['cooperativas','feiras','mercados locais']}
LABELS=['praga','irrigacao','adubacao','clima','comercializacao']
def gerar_dataset(n_por_classe=120,seed=42):
 rng=random.Random(seed); xs=[]; ys=[]
 for label,templates in TEMPLATES.items():
  for _ in range(n_por_classe):
   s=rng.choice(templates)
   for k,vals in VALS.items(): s=s.replace('{'+k+'}',rng.choice(vals))
   xs.append(s); ys.append(LABELS.index(label))
 order=list(range(len(xs))); rng.shuffle(order)
 return [xs[i] for i in order],np.array([ys[i] for i in order])
def main():
 fixar_semente(); textos,y=gerar_dataset(); tok=Tokenizador().fit(textos); X=tok.transform(textos)
 Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
 import tensorflow as tf
 for nome,model in [('lstm',construir_lstm(len(tok.vocab),len(LABELS))),('transformer',construir_transformer(len(tok.vocab),len(LABELS)))]:
  model.compile(optimizer='adam',loss='sparse_categorical_crossentropy',metrics=['accuracy'])
  hist=model.fit(Xtr,ytr,validation_data=(Xv,yv),epochs=8,batch_size=32,verbose=1)
  pred=model.predict(Xv,verbose=0).argmax(axis=1)
  print('===',nome,'==='); print(classification_report(yv,pred,target_names=LABELS,zero_division=0))
  saida=Path(__file__).resolve().parents[1]/'modelos_salvos'; saida.mkdir(parents=True,exist_ok=True); model.save(str(saida/f'{nome}_duvidas.keras'))
  (Path(__file__).resolve().parents[1]/'modelos_salvos'/'tokenizador.json').write_text(json.dumps({'vocab':tok.vocab,'max_len':tok.max_len,'labels':LABELS},ensure_ascii=False),encoding='utf-8')
if __name__=='__main__': main()
