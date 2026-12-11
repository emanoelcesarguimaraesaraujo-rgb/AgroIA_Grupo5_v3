"""CNN própria em TensorFlow/Keras. Entrada RGB 128x128; mesma estrutura conceitual do modelo PyTorch."""
def construir_cnn_tf(num_classes):
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.Input((128,128,3)),
        tf.keras.layers.Rescaling(1./255),
        tf.keras.layers.RandomFlip("horizontal"), tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.Conv2D(32,3,padding="same",activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64,3,padding="same",activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128,3,padding="same",activation="relu"), tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Dropout(.25), tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(64,activation="relu"), tf.keras.layers.Dropout(.30),
        tf.keras.layers.Dense(num_classes,activation="softmax")])
