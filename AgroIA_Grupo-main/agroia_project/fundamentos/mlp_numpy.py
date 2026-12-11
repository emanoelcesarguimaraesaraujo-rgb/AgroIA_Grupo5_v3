import numpy as np
from . import ativacoes as A

class MLP:
    """MLP 1 camada oculta, backpropagation manual e BCE para saída sigmoide."""
    def __init__(self,n_inputs,n_hidden,n_outputs=1,activation="relu",seed=42):
        if activation not in ("sigmoid","tanh","relu"): raise ValueError("Ativação inválida")
        self.activation=activation; rng=np.random.default_rng(seed)
        self.W1=rng.normal(0,np.sqrt(2/n_inputs),(n_inputs,n_hidden)); self.b1=np.zeros((1,n_hidden))
        self.W2=rng.normal(0,np.sqrt(2/n_hidden),(n_hidden,n_outputs)); self.b2=np.zeros((1,n_outputs))
        self.loss_history=[]; self.accuracy_history=[]
    def _act(self,z): return {"sigmoid":A.sigmoid,"tanh":A.tanh,"relu":A.relu}[self.activation](z)
    def _deriv(self,z): return {"sigmoid":A.sigmoid_derivative,"tanh":A.tanh_derivative,"relu":A.relu_derivative}[self.activation](z)
    def forward(self,X):
        X=np.asarray(X,float); self.z1=X@self.W1+self.b1; self.a1=self._act(self.z1)
        self.z2=self.a1@self.W2+self.b2; self.a2=A.sigmoid(self.z2); return self.a2
    def backward(self,X,y,lr=0.01):
        X=np.asarray(X,float); y=np.asarray(y,float).reshape(-1,self.b2.shape[1]); m=len(X)
        pred=self.forward(X); dz2=(pred-y)/m; dW2=self.a1.T@dz2; db2=dz2.sum(axis=0,keepdims=True)
        dz1=(dz2@self.W2.T)*self._deriv(self.z1); dW1=X.T@dz1; db1=dz1.sum(axis=0,keepdims=True)
        grads={"W1":dW1.copy(),"b1":db1.copy(),"W2":dW2.copy(),"b2":db2.copy()}
        self.W2-=lr*dW2; self.b2-=lr*db2; self.W1-=lr*dW1; self.b1-=lr*db1
        return grads
    def fit(self,X,y,epochs=200,lr=0.03):
        X=np.asarray(X,float); y=np.asarray(y,float).reshape(-1,1)
        for _ in range(epochs):
            p=self.forward(X); self.backward(X,y,lr)
            p=np.clip(p,1e-8,1-1e-8); loss=-np.mean(y*np.log(p)+(1-y)*np.log(1-p))
            self.loss_history.append(float(loss)); self.accuracy_history.append(float(np.mean((p>=.5)==y)))
        return self
    def predict_proba(self,X): return self.forward(X)
    def predict(self,X,threshold=.5): return (self.predict_proba(X)>=threshold).astype(int)
