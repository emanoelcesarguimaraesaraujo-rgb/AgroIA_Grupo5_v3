from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ..fundamentos.mlp_numpy import MLP
from .sementes import fixar_semente

def dados_climaticos_sinteticos(n=1200,seed=42):
    rng=np.random.default_rng(seed); umidade=rng.uniform(20,100,n); temp=rng.uniform(15,40,n); chuva=rng.uniform(0,100,n)
    risco=((umidade>72)&(temp>24)&(chuva>25)).astype(int)
    X=np.column_stack([umidade/100,temp/40,chuva/100]); return X,risco.reshape(-1,1)

def treinar_mlp_clima(activation="relu",epochs=5000):
    fixar_semente(); X,y=dados_climaticos_sinteticos(); Xtr,Xv,ytr,yv=train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    model=MLP(3,12,1,activation=activation,seed=42).fit(Xtr,ytr,epochs=epochs,lr=.5)
    acc=float(np.mean(model.predict(Xv)==yv)); return model,acc
