import pytest

def test_cnn_torch_formato():
 torch=pytest.importorskip('torch'); from ..modelos.cnn_torch import construir_cnn_torch
 m=construir_cnn_torch(4); y=m(torch.zeros(2,3,128,128)); assert tuple(y.shape)==(2,4)
def test_pipeline_vazio():
 from ..modelos.embeddings import vetorizar_bag
 X,v=vetorizar_bag(['']); assert X.shape[0]==1 and X.shape[1]==0
