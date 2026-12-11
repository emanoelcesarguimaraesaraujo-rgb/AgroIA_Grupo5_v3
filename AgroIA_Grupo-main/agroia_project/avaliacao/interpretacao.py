import numpy as np

def gradcam(model,imagem,ultima_conv_layer):
    """Grad-CAM para modelo Keras classificador; imagem em lote (1,H,W,3)."""
    import tensorflow as tf
    grad_model=tf.keras.Model(model.inputs,[model.get_layer(ultima_conv_layer).output,model.output])
    with tf.GradientTape() as tape:
        conv, pred=grad_model(imagem); classe=tf.argmax(pred[0]); score=pred[:,classe]
    grads=tape.gradient(score,conv); pesos=tf.reduce_mean(grads,axis=(0,1,2))
    mapa=tf.reduce_sum(conv[0]*pesos,axis=-1); mapa=tf.maximum(mapa,0)
    return (mapa/(tf.reduce_max(mapa)+1e-8)).numpy()

def explicar_texto_atencao(tokens,pesos):
    if len(tokens)!=len(pesos): raise ValueError("Tokens e pesos precisam ter o mesmo tamanho")
    return sorted(zip(tokens,[float(x) for x in pesos]),key=lambda x:x[1],reverse=True)
