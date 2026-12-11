import numpy as np
import pytest
from ..fundamentos.perceptron_numpy import Perceptron
from ..fundamentos.mlp_numpy import MLP

def test_perceptron_forward_shape():
 p=Perceptron(2); assert p.forward(np.array([[0,1],[1,0]])).shape==(2,)
def test_perceptron_dimensao_invalida():
 with pytest.raises(ValueError): Perceptron(2).fit(np.ones((3,2)),np.ones(2))
def test_mlp_forward_shape():
 m=MLP(3,4); assert m.forward(np.ones((5,3))).shape==(5,1)
def test_mlp_gradiente_numerico():
 m=MLP(2,3,1,activation='tanh',seed=2); X=np.array([[.2,.4]]); y=np.array([[1.]])
 m.forward(X); grads=m.backward(X,y,lr=0.0); eps=1e-5; original=m.W1[0,0]
 def loss():
  p=np.clip(m.forward(X),1e-8,1-1e-8); return float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p)))
 m.W1[0,0]=original+eps; lp=loss(); m.W1[0,0]=original-eps; lm=loss(); m.W1[0,0]=original
 assert np.isclose(grads['W1'][0,0],(lp-lm)/(2*eps),atol=1e-4)
