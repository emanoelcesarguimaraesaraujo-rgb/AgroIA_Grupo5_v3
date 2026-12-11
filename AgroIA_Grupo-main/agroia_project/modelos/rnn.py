def construir_lstm(vocab_size,num_classes,max_len=40,embedding_dim=64,hidden=64):
    import tensorflow as tf
    inp=tf.keras.Input(shape=(max_len,)); x=tf.keras.layers.Embedding(vocab_size,embedding_dim,mask_zero=True)(inp)
    x=tf.keras.layers.LSTM(hidden)(x); x=tf.keras.layers.Dropout(.25)(x)
    out=tf.keras.layers.Dense(num_classes,activation="softmax")(x)
    return tf.keras.Model(inp,out)
