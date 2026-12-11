def construir_mobilenetv2(num_classes,weights="imagenet",trainable_base=False):
    import tensorflow as tf
    base=tf.keras.applications.MobileNetV2(input_shape=(160,160,3),include_top=False,weights=weights)
    base.trainable=trainable_base
    inputs=tf.keras.Input((160,160,3)); x=tf.keras.applications.mobilenet_v2.preprocess_input(inputs)
    x=base(x,training=False); x=tf.keras.layers.GlobalAveragePooling2D()(x); x=tf.keras.layers.Dropout(.2)(x)
    outputs=tf.keras.layers.Dense(num_classes,activation="softmax")(x)
    return tf.keras.Model(inputs,outputs),base

def configurar_estrategia(modelo,base,estrategia):
    if estrategia=="zero": base.trainable=True
    elif estrategia=="congelado": base.trainable=False
    elif estrategia=="finetuning":
        base.trainable=True
        for layer in base.layers[:-30]: layer.trainable=False
    else: raise ValueError("Use zero, congelado ou finetuning")
    return modelo
