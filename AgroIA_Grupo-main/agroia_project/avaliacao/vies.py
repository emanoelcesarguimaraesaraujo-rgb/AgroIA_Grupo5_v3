import pandas as pd
from .metricas import avaliar

def metricas_por_subgrupo(y_true,y_pred,grupos):
    """Compara desempenho por subgrupo sintético (ex.: cultura ou origem da foto)."""
    df=pd.DataFrame({"y":y_true,"pred":y_pred,"grupo":grupos}); saida={}
    for nome,parte in df.groupby("grupo"):
        saida[str(nome)]=avaliar(parte.y,parte.pred)
    return saida
