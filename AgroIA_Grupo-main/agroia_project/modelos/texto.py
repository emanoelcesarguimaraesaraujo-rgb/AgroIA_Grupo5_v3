import re
class Tokenizador:
    def __init__(self,max_vocab=3000,max_len=40): self.max_vocab=max_vocab; self.max_len=max_len; self.vocab={"<PAD>":0,"<UNK>":1}
    def _tokens(self,texto): return re.findall(r"[a-zà-ÿ0-9]+",texto.lower())
    def fit(self,textos):
        from collections import Counter
        c=Counter(t for s in textos for t in self._tokens(s))
        self.vocab.update({w:i+2 for i,(w,_) in enumerate(c.most_common(self.max_vocab-2))}); return self
    def transform(self,textos):
        import numpy as np
        X=np.zeros((len(textos),self.max_len),dtype='int32')
        for i,s in enumerate(textos):
            ids=[self.vocab.get(t,1) for t in self._tokens(s)][:self.max_len]; X[i,:len(ids)]=ids
        return X
