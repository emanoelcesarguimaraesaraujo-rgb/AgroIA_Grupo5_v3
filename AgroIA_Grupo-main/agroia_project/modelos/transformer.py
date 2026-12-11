def construir_transformer(vocab_size,num_classes,max_len=40,dim=64,heads=4):
    import tensorflow as tf
    class PositionalEmbedding(tf.keras.layers.Layer):
        def __init__(self): super().__init__(); self.token=tf.keras.layers.Embedding(vocab_size,dim); self.pos=tf.keras.layers.Embedding(max_len,dim)
        def call(self,x):
            n=tf.shape(x)[-1]; p=tf.range(start=0,limit=n,delta=1); return self.token(x)+self.pos(p)
    inp=tf.keras.Input(shape=(max_len,)); x=PositionalEmbedding()(inp)
    att=tf.keras.layers.MultiHeadAttention(num_heads=heads,key_dim=dim//heads)(x,x)
    x=tf.keras.layers.LayerNormalization()(x+att)
    ff=tf.keras.layers.Dense(dim*2,activation="relu")(x); ff=tf.keras.layers.Dense(dim)(ff)
    x=tf.keras.layers.LayerNormalization()(x+ff); x=tf.keras.layers.GlobalAveragePooling1D()(x)
    out=tf.keras.layers.Dense(num_classes,activation="softmax")(x)
    return tf.keras.Model(inp,out)
