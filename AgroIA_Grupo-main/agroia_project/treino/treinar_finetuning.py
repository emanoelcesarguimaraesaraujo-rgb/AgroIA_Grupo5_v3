import argparse
from pathlib import Path
import tensorflow as tf
from ..modelos.finetuning import construir_mobilenetv2,configurar_estrategia
from .sementes import fixar_semente

def main():
 p=argparse.ArgumentParser(); p.add_argument('--dados',required=True); p.add_argument('--epocas',type=int,default=5); a=p.parse_args(); fixar_semente()
 base=Path(a.dados); tr=tf.keras.utils.image_dataset_from_directory(base/'train',image_size=(160,160),batch_size=32); va=tf.keras.utils.image_dataset_from_directory(base/'val',image_size=(160,160),batch_size=32,shuffle=False)
 for estrategia in ['zero','congelado','finetuning']:
  model,backbone=construir_mobilenetv2(len(tr.class_names),weights='imagenet',trainable_base=(estrategia=='zero'))
  configurar_estrategia(model,backbone,estrategia); model.compile(optimizer=tf.keras.optimizers.Adam(1e-4),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
  model.fit(tr,validation_data=va,epochs=a.epocas)
  saida = Path(__file__).resolve().parents[1] / "modelos_salvos"
  saida.mkdir(parents=True, exist_ok=True)
  model.save(saida / f"mobilenet_{estrategia}.keras")
if __name__=='__main__': main()
