"""Figura do artigo: Grad-CAM dos acertos de vias aéreas, linha de base x 2,5D + recorte.

    python -m scripts.figura_artigo_gradcam

Recorta os 3 painéis da linha "vias aéreas: acerto" dos Grad-CAMs da expiração já
gerados por scripts.avaliacao_final e monta uma figura 2 x 3:
  (a) results/artigo_linha_base/gradcam_expiracao.png  (linha de base, imagem inteira)
  (b) results/final/gradcam_expiracao.png              (2,5D + recorte do pulmão)

Os painéis são achados automaticamente: na figura de origem, cada painel é um bloco
quase sem pixels brancos, e os títulos são faixas finas de texto. A projeção da
fração de pixels não brancos por linha (e depois por coluna, dentro da faixa) dá os
blocos; o script exige 3 colunas por linha e para se não encontrar.

Qual linha é "vias aéreas: acerto": avaliacao_final desenha, por classe, as linhas
acerto / real não detectado / falso positivo e OMITE as vazias. Na expiração (binária)
os erros vêm aos pares (normal não detectado = falso positivo de vias aéreas e
vice-versa), então com n linhas a de vias aéreas: acerto é a de índice 1 + (n - 2) / 2:
a 4ª de 6, ou a 3ª de 4 (a linha de base seed 42 não tem vias aéreas não detectadas).
Os títulos individuais dos painéis ficam de fora (só a imagem é recortada).

Saída: results/artigo/gradcam_vias_aereas.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src import config

COLUNAS = 3
FONTES = [
    (config.RESULTS_DIR / "artigo_linha_base" / "gradcam_expiracao.png", "(a) Linha de base (imagem inteira)"),
    (config.RESULTS_DIR / "final" / "gradcam_expiracao.png", "(b) 2,5D + recorte do pulmão"),
]
SAIDA = config.RESULTS_DIR / "artigo" / "gradcam_vias_aereas.png"


def _blocos(frac, limiar, tam_min):
    """Trechos contíguos [ini, fim) onde frac > limiar, com comprimento >= tam_min."""
    dentro = np.concatenate([[False], frac > limiar, [False]])
    bordas = np.flatnonzero(np.diff(dentro.astype(int)))
    pares = bordas.reshape(-1, 2)
    return [(a, b) for a, b in pares if b - a >= tam_min]


def paineis(caminho):
    """Lista LINHAS x COLUNAS de caixas (x0, y0, x1, y1) dos painéis de imagem."""
    img = np.asarray(Image.open(caminho).convert("RGB")).astype(int)
    nao_branco = (img < 245).any(axis=2)
    tam_min = 0.05 * nao_branco.shape[1]   # descarta faixas finas (texto, bordas)
    # faixas horizontais: linhas da imagem em que os painéis ocupam boa parte da largura
    faixas = _blocos(nao_branco.mean(1), 0.5, tam_min)
    if len(faixas) not in (2, 4, 6):
        raise SystemExit(f"{caminho}: esperava 2, 4 ou 6 linhas de painéis, achei {len(faixas)}: {faixas}")
    grade = []
    for y0, y1 in faixas:
        cols = _blocos(nao_branco[y0:y1].mean(0), 0.5, tam_min)
        if len(cols) != COLUNAS:
            raise SystemExit(f"{caminho}: faixa y={y0}-{y1}: esperava {COLUNAS} painéis, achei {len(cols)}: {cols}")
        grade.append([(x0, y0, x1, y1) for x0, x1 in cols])
    return grade


def main():
    fig, axes = plt.subplots(len(FONTES), COLUNAS, figsize=(7.5, 5.2))
    for linha, (caminho, titulo) in zip(axes, FONTES):
        if not caminho.exists():
            raise SystemExit(f"falta {caminho} (rode scripts.avaliacao_final antes)")
        img = Image.open(caminho).convert("RGB")
        grade = paineis(caminho)
        i_linha = 1 + (len(grade) - 2) // 2       # ver docstring
        caixas = grade[i_linha]
        for ax, caixa in zip(linha, caixas):
            ax.imshow(img.crop(caixa))
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
        linha[0].set_title(titulo, loc="left", fontsize=10, x=0.0)
        print(f"{caminho.relative_to(config.ROOT)}: {len(grade)} linhas, usando a {i_linha + 1}ª: {caixas}")
    fig.tight_layout(h_pad=1.2, w_pad=0.4)
    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(SAIDA, dpi=200, facecolor="white")
    plt.close(fig)
    print(f"salvo em {SAIDA.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
