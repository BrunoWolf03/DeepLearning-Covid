"""Etapa 3: intensidade por classe e split, fundo preto e fração de pulmão por slice.

    python -m scripts.intensidade

Para cada slice (todo o dataset):
  media, mediana        intensidade (0-255) da imagem inteira
  frac_fundo            fração de pixels < 10 (ar fora do corpo + bordas pretas)
  media_corpo           média só dentro do corpo (máscara = maior componente > 60, preenchida)
  frac_pulmao           fração da imagem que é "pulmão" (pixels escuros < 60 DENTRO do corpo,
                        depois de abertura morfológica); 0 = corte sem pulmão (abdome, pescoço)
Saída: results/intensidade/intensidade_slices.csv, resumo.txt, histogramas.png
O CSV é usado depois na análise de erros (atalho de anatomia).
"""

import csv
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from src import config
from src.dados import carregar_indice

SAIDA = config.RESULTS_DIR / "intensidade"
LIMIAR_CORPO = 60


def medir(path):
    a = np.asarray(Image.open(path).convert("L").resize((256, 256)), dtype=np.float32)
    corpo = a > LIMIAR_CORPO
    rotulos, n = ndimage.label(corpo)
    if n:
        maior = np.argmax(ndimage.sum(corpo, rotulos, range(1, n + 1))) + 1
        corpo = ndimage.binary_fill_holes(rotulos == maior)
    else:
        corpo = np.zeros_like(corpo)
    pulmao = ndimage.binary_opening(corpo & (a < LIMIAR_CORPO), iterations=2)
    return {
        "media": float(a.mean()), "mediana": float(np.median(a)),
        "frac_fundo": float((a < 10).mean()),
        "frac_corpo": float(corpo.mean()),
        "media_corpo": float(a[corpo].mean()) if corpo.any() else float("nan"),
        "frac_pulmao": float(pulmao.mean()),
    }


def main():
    SAIDA.mkdir(parents=True, exist_ok=True)
    registros = carregar_indice()
    linhas = []
    for i, r in enumerate(registros):
        linhas.append({"caminho": r.caminho, "conjunto": r.conjunto, "fase": r.fase, "classe": r.classe,
                       "paciente": r.paciente, "uid": r.uid, **medir(r.path)})
        if i % 1000 == 0:
            print(i, len(registros), flush=True)
    with open(SAIDA / "intensidade_slices.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)

    grupos = defaultdict(list)
    for l in linhas:
        split = "teste" if l["conjunto"] == "teste" else "treino+val"
        grupos[(l["fase"], l["classe"], split)].append(l)
    chaves = ["media", "mediana", "frac_fundo", "frac_corpo", "media_corpo", "frac_pulmao"]
    texto = ["INTENSIDADE POR FASE, CLASSE E SPLIT (mediana [p25-p75])", "",
             f"{'fase':<11}{'classe':<15}{'split':<11}{'n':>5}" + "".join(f"{k:>20}" for k in chaves)]
    for chave in sorted(grupos):
        g = grupos[chave]
        cel = []
        for k in chaves:
            v = np.array([x[k] for x in g])
            v = v[~np.isnan(v)]
            cel.append(f"{np.median(v):.2f} [{np.percentile(v, 25):.2f}-{np.percentile(v, 75):.2f}]")
        texto.append(f"{chave[0]:<11}{chave[1]:<15}{chave[2]:<11}{len(g):>5}" + "".join(f"{c:>20}" for c in cel))
    sem = defaultdict(lambda: [0, 0])
    for l in linhas:
        split = "teste" if l["conjunto"] == "teste" else "treino+val"
        s = sem[(l["fase"], l["classe"], split)]
        s[0] += l["frac_pulmao"] < 0.01
        s[1] += 1
    texto += ["", "slices SEM pulmão (frac_pulmao < 1%):"]
    for k in sorted(sem):
        texto.append(f"  {k[0]:<11}{k[1]:<15}{k[2]:<11}{sem[k][0]:>5} de {sem[k][1]:>5} ({sem[k][0] / sem[k][1]:.0%})")
    (SAIDA / "resumo.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto))

    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5))
    cores = {"treino+val": "#2a78d6", "teste": "#eb6834"}
    for linha_ax, fase in zip(axes, config.FASES):
        for ax, k in zip(linha_ax, ["media", "media_corpo", "frac_pulmao"]):
            for split, cor in cores.items():
                v = np.array([l[k] for l in linhas if l["fase"] == fase and
                              ("teste" if l["conjunto"] == "teste" else "treino+val") == split])
                v = v[~np.isnan(v)]
                ax.hist(v, bins=50, density=True, histtype="step", lw=2, color=cor, label=f"{split} (n={len(v)})")
            ax.set_title(f"{fase} · {k}", loc="left", fontsize=10)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(SAIDA / "histogramas.png", dpi=120, facecolor="white")


if __name__ == "__main__":
    main()
