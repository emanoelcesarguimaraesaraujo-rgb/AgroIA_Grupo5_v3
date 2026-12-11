from ..avaliacao.metricas import avaliar

def test_metricas_basicas():
 r=avaliar([0,1,1],[0,1,0]); assert 0<=r['f1_macro']<=1; assert len(r['matriz_confusao'])==2
def test_classe_ausente():
 r=avaliar([0,0],[0,0],labels=[0,1]); assert r['por_classe']['1']['recall']==0.0
