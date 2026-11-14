"""Salva uma grade de slices por classe, como o modelo os recebe (após os transforms).

Uso (na raiz do projeto):
    python -m scripts.visualizar_amostras
Gera results/amostras_<fase>.png com uma linha por classe: as primeiras colunas
sem augmentation (avaliação) e as últimas com augmentation (treino).
"""

import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from src import config
from src.dados import carregar_indice, desnormalizar, filtrar, transform_avaliacao, transform_treino

N_POR_TIPO = 4


def main():
    random.seed(config.SEED)
    registros = carregar_indice()
    tf_aval, tf_treino = transform_avaliacao(), transform_treino()

    for fase, classes in config.CLASSES_POR_FASE.items():
        fig, axes = plt.subplots(len(classes), 2 * N_POR_TIPO, figsize=(2 * N_POR_TIPO * 2, len(classes) * 2.2))
        for linha, classe in enumerate(classes):
            candidatos = [r for r in filtrar(registros, fase=fase, conjunto="treino") if r.classe == classe]
            for col, r in enumerate(random.sample(candidatos, 2 * N_POR_TIPO)):
                tf = tf_aval if col < N_POR_TIPO else tf_treino
                with Image.open(r.path) as im:
                    tensor = tf(im.convert("L"))
                ax = axes[linha, col]
                ax.imshow(desnormalizar(tensor), cmap="gray")
                ax.set_xticks([])
                ax.set_yticks([])
                if col == 0:
                    ax.set_ylabel(classe, fontsize=11)
                if linha == 0:
                    ax.set_title("avaliação" if col < N_POR_TIPO else "treino (aug)", fontsize=9)
        fig.suptitle(f"{fase}: amostras do treino após os transforms")
        fig.tight_layout()
        saida = config.RESULTS_DIR / f"amostras_{fase}.png"
        fig.savefig(saida, dpi=80)
        plt.close(fig)
        print(f"salvo {saida.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
