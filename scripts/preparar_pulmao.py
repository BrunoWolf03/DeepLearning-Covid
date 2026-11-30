"""Recorte e máscara do pulmão (experimento contra o atalho anatômico, 28/11/2026).

    python -m scripts.preparar_pulmao
    python -m scripts.preparar_pulmao --caixas   # só a caixa do recorte de cada slice (2,5D)

Para cada slice do índice (treino, validação e teste), a 512 px:
  corpo   = maior componente com intensidade > 60, com buracos preenchidos
  pulmão  = pixels escuros (< 60) dentro do corpo, sem componentes pequenos
            (< 0,3% da imagem: gás, traqueia fina), depois FECHAMENTO com disco de
            raio 20 px e preenchimento de buracos (traz de volta lesões densas
            DENTRO do pulmão: fibrose, consolidação) e dilatação de 4 px.
Variantes salvas em data/preproc/<variante>/<uid>.png (fora do git):
  recorte  caixa quadrada em volta do pulmão (+ margem), sem apagar nada.
           Sem pulmão: caixa do corpo.
  mascara  mesma caixa, com tudo fora da máscara do pulmão = 0 (some o coração,
           o mediastino e a parede). Sem pulmão: imagem preta.
Também salva results/pulmao/amostras_mascara.png (controle visual) e
results/pulmao/area_pulmao.csv.
--caixas: não regrava imagens; salva results/pulmao/caixas_recorte.csv (uid, y0, y1,
x0, x1 a 512 px), usado pelo 2,5D + recorte para cortar os 3 canais com a caixa do
slice central (src/dados.py: SliceDataset).
"""

import argparse
import csv
from multiprocessing import Pool

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from scipy import ndimage

from src import config
from src.dados import carregar_indice

DESTINO = config.DATA_DIR / "preproc"
LIMIAR = 60
TAM = 512
MIN_FRAC_COMP = 0.003
MIN_FRAC_PULMAO = 0.01
RAIO_FECHAMENTO = 20


def disco(r):
    y, x = np.ogrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


DISCO = disco(RAIO_FECHAMENTO)


def mascaras(a):
    corpo = a > LIMIAR
    rot, n = ndimage.label(corpo)
    if n == 0:
        return np.zeros_like(corpo), np.zeros_like(corpo)
    maior = np.argmax(ndimage.sum(corpo, rot, range(1, n + 1))) + 1
    corpo = ndimage.binary_fill_holes(rot == maior)
    escuro = ndimage.binary_opening(corpo & (a <= LIMIAR), iterations=2)
    rot, n = ndimage.label(escuro)
    if n:
        areas = ndimage.sum(escuro, rot, range(1, n + 1))
        manter = np.flatnonzero(areas >= MIN_FRAC_COMP * a.size) + 1
        escuro = np.isin(rot, manter)
    # pad para o fechamento não colar na borda
    p = RAIO_FECHAMENTO + 2
    pulmao = ndimage.binary_closing(np.pad(escuro, p), structure=DISCO)[p:-p, p:-p]
    pulmao = ndimage.binary_dilation(ndimage.binary_fill_holes(pulmao), iterations=4) & corpo
    return corpo, pulmao


def caixa(m, margem=12):
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    lado = max(y1 - y0, x1 - x0) + 2 * margem
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0, x0 = max(0, cy - lado // 2), max(0, cx - lado // 2)
    y1, x1 = min(TAM, y0 + lado), min(TAM, x0 + lado)
    return y0, y1, x0, x1


def caixa_recorte(a):
    """(corpo, pulmão, tem pulmão, fração, caixa) de uma imagem 512x512."""
    corpo, pulmao = mascaras(a)
    frac = float(pulmao.mean())
    tem = frac >= MIN_FRAC_PULMAO
    ref = pulmao if tem else corpo
    cx = caixa(ref) if ref.any() else (0, TAM, 0, TAM)
    return corpo, pulmao, tem, frac, cx


def abrir_512(caminho):
    return np.asarray(Image.open(config.ROOT / caminho).convert("L").resize((TAM, TAM)), dtype=np.uint8)


def so_caixa(args):
    caminho, uid = args
    return (uid, *(int(v) for v in caixa_recorte(abrir_512(caminho))[4]))


def processar(args):
    caminho, uid = args
    a = abrir_512(caminho)
    corpo, pulmao, tem, frac, (y0, y1, x0, x1) = caixa_recorte(a)
    rec = a[y0:y1, x0:x1]
    msk = (a * pulmao)[y0:y1, x0:x1] if tem else np.zeros((64, 64), np.uint8)
    Image.fromarray(rec).save(DESTINO / "recorte" / f"{uid}.png")
    Image.fromarray(msk).save(DESTINO / "mascara" / f"{uid}.png")
    return uid, frac, tem


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caixas", action="store_true", help="só salva results/pulmao/caixas_recorte.csv")
    if ap.parse_args().caixas:
        registros = carregar_indice()
        with Pool(6) as pool:
            res = pool.map(so_caixa, [(r.caminho, r.uid) for r in registros], chunksize=32)
        with open(config.RESULTS_DIR / "pulmao" / "caixas_recorte.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["uid", "y0", "y1", "x0", "x1"])
            w.writerows(res)
        print(f"{len(res)} caixas em results/pulmao/caixas_recorte.csv")
        return
    for v in ("recorte", "mascara"):
        (DESTINO / v).mkdir(parents=True, exist_ok=True)
    saida = config.RESULTS_DIR / "pulmao"
    saida.mkdir(parents=True, exist_ok=True)
    registros = carregar_indice()
    with Pool(6) as pool:
        res = pool.map(processar, [(r.caminho, r.uid) for r in registros], chunksize=32)
    with open(saida / "area_pulmao.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["uid", "frac_pulmao_mascara", "tem_pulmao"])
        w.writerows(res)
    info = {u: t for u, _, t in res}
    for fase in config.FASES:
        for classe in config.CLASSES_POR_FASE[fase]:
            for conj in ("treino", "teste"):
                sel = [r for r in registros if r.fase == fase and r.classe == classe and
                       (r.conjunto == "teste") == (conj == "teste")]
                sem = sum(not info[r.uid] for r in sel)
                print(f"{fase:<11}{classe:<15}{conj:<7} sem pulmão {sem:>5} de {len(sel):>5}")

    # controle visual: 3 exemplos por (fase, classe), do teste
    rng = np.random.default_rng(0)
    exemplos = []
    for fase in config.FASES:
        for classe in config.CLASSES_POR_FASE[fase]:
            sel = [r for r in registros if r.fase == fase and r.classe == classe and r.conjunto == "teste"]
            exemplos += [(fase, classe, sel[i]) for i in rng.choice(len(sel), 3, replace=False)]
    fig, axes = plt.subplots(len(exemplos) // 3, 9, figsize=(16, 1.9 * len(exemplos) // 3))
    for k, (fase, classe, r) in enumerate(exemplos):
        a = np.asarray(Image.open(r.path).convert("L").resize((TAM, TAM)))
        _, pulmao = mascaras(a.astype(np.uint8))
        linha, col = k // 3, 3 * (k % 3)
        axes[linha, col].imshow(a, cmap="gray")
        axes[linha, col].contour(pulmao, levels=[0.5], colors="#eb6834", linewidths=0.8)
        axes[linha, col].set_title(f"{classe} · {r.paciente} z{r.ordem_z}", fontsize=7)
        axes[linha, col + 1].imshow(np.asarray(Image.open(DESTINO / "recorte" / f"{r.uid}.png")), cmap="gray")
        axes[linha, col + 1].set_title("recorte", fontsize=7)
        axes[linha, col + 2].imshow(np.asarray(Image.open(DESTINO / "mascara" / f"{r.uid}.png")), cmap="gray",
                                    vmin=0, vmax=255)
        axes[linha, col + 2].set_title("máscara", fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(saida / "amostras_mascara.png", dpi=100, facecolor="white")


if __name__ == "__main__":
    main()
