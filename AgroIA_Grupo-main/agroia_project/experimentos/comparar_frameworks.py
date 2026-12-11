"""Treina as CNNs separadamente; compare os logs com o mesmo split, épocas e hardware.
Execute: python -m treino.treinar_cnn_tf --dados dados/folhas_split
         python -m treino.treinar_cnn_torch --dados dados/folhas_split
Registre acurácia/F1, tempo, parâmetros e tamanho em resultados.csv.
"""
from ..modelos.cnn_tf import construir_cnn_tf
from ..modelos.cnn_torch import construir_cnn_torch

def contar_parametros():
 import tensorflow as tf, torch
 a=construir_cnn_tf(5); a.build((None,128,128,3))
 b=construir_cnn_torch(5)
 print('TensorFlow params:',a.count_params()); print('PyTorch params:',sum(p.numel() for p in b.parameters()))
if __name__=='__main__': contar_parametros()
