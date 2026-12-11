import numpy as np
class Perceptron:
    """Perceptron binário simples implementado somente com NumPy."""
    def __init__(self,n_features,lr=0.1,epochs=100,seed=42):
        self.lr=lr; self.epochs=epochs; rng=np.random.default_rng(seed)
        self.weights=rng.normal(0,0.1,n_features); self.bias=0.0
    def forward(self,X): return (np.asarray(X)@self.weights+self.bias>=0).astype(int)
    def fit(self,X,y):
        X=np.asarray(X,float); y=np.asarray(y).astype(int).ravel()
        if X.ndim!=2 or len(X)!=len(y): raise ValueError("Dimensões incompatíveis")
        for _ in range(self.epochs):
            for xi,yi in zip(X,y):
                pred=int(xi@self.weights+self.bias>=0); erro=yi-pred
                self.weights += self.lr*erro*xi; self.bias += self.lr*erro
        return self
