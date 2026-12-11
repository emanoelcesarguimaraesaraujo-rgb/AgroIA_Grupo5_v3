import argparse
import json
from pathlib import Path

from ..modelos.cnn_tf import construir_cnn_tf
from .sementes import fixar_semente


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dados", required=True)
    parser.add_argument("--epocas", type=int, default=10)
    args = parser.parse_args()

    fixar_semente()
    import tensorflow as tf

    base = Path(args.dados)
    treino = tf.keras.utils.image_dataset_from_directory(
        base / "train",
        image_size=(128, 128),
        batch_size=32,
    )
    validacao = tf.keras.utils.image_dataset_from_directory(
        base / "val",
        image_size=(128, 128),
        batch_size=32,
        shuffle=False,
    )

    modelo = construir_cnn_tf(len(treino.class_names))
    modelo.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    historico = modelo.fit(
        treino,
        validation_data=validacao,
        epochs=args.epocas,
    )

    saida = Path(__file__).resolve().parents[1] / "modelos_salvos"
    saida.mkdir(exist_ok=True)
    modelo.save(saida / "cnn_folhas.keras")
    (saida / "cnn_folhas_classes.json").write_text(
        json.dumps(list(treino.class_names), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Classes:", treino.class_names)
    print("Histórico:", historico.history)
    print("Modelo e nomes das classes salvos em:", saida.resolve())


if __name__ == "__main__":
    main()
