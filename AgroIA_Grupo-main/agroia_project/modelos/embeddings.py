import numpy as np

def vetorizar_bag(textos,vocab=None):
    tokens=[t.lower().split() for t in textos]
    if vocab is None: vocab={w:i for i,w in enumerate(sorted({w for linha in tokens for w in linha}))}
    X=np.zeros((len(tokens),len(vocab)),dtype=float)
    for i,linha in enumerate(tokens):
        for w in linha:
            if w in vocab: X[i,vocab[w]]+=1
    return X,vocab

def buscar_similar(pergunta,base_perguntas,top_k=1):
    corpus=[pergunta]+list(base_perguntas); X,_=vetorizar_bag(corpus)
    q=X[0]; docs=X[1:]; den=np.linalg.norm(docs,axis=1)*np.linalg.norm(q)
    sims=np.divide(docs@q,den,out=np.zeros(len(docs)),where=den>0)
    return sorted(enumerate(sims),key=lambda x:x[1],reverse=True)[:top_k]
