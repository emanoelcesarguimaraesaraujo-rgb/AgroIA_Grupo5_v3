"""Baseline MLP para imagem achatada; use o mesmo split do treinamento CNN."""
def construir_mlp_imagem(num_classes,input_shape=(128,128,3)):
    import tensorflow as tf
    inp=tf.keras.Input(input_shape); x=tf.keras.layers.Rescaling(1./255)(inp); x=tf.keras.layers.Flatten()(x)
    x=tf.keras.layers.Dense(256,activation='relu')(x); x=tf.keras.layers.Dropout(.4)(x)
    x=tf.keras.layers.Dense(128,activation='relu')(x); out=tf.keras.layers.Dense(num_classes,activation='softmax')(x)
    return tf.keras.Model(inp,out)
