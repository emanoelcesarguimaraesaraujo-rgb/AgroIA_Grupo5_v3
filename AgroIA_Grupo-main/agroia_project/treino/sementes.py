import os,random,numpy as np
SEED=42
def fixar_semente(seed=SEED):
    os.environ["PYTHONHASHSEED"]=str(seed); random.seed(seed); np.random.seed(seed)
    try:
        import tensorflow as tf; tf.keras.utils.set_random_seed(seed)
    except ImportError: pass
    try:
        import torch; torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    except ImportError: pass
