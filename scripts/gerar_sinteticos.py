"""Gera slices sintéticos com a GAN treinada e avalia a qualidade deles.

Uso (na raiz do projeto):
    python -m scripts.gerar_sinteticos --nome expiracao_128 --n 1000

Saídas:
    data/sintetico/<nome>/<classe>/gan_00000.png ...   (fora do git, reprodutível)
    results/gan/<nome>/avaliacao.txt                    métricas abaixo
    results/gan/<nome>/reais_x_sinteticos.png           grade lado a lado
    results/gan/<nome>/vizinhos.png                     sintético x vizinho mais próximo no treino

Avaliação:
  1. KID (Kernel Inception Distance, Bińkowski et al., 2018) com features da
     MobileNetV2 ImageNet (não da Inception: os valores só servem para comparar
     entre si, não com a literatura). Funciona com poucas amostras, ao contrário
     do FID. Referências: KID entre reais de treino e reais de VALIDAÇÃO da mesma
     classe (o "piso" realista) e entre as duas classes reais.
  2. Memorização: distância de cada sintético ao vizinho mais próximo no treino,
     comparada com a mesma distância para imagens reais da validação (que a GAN
     nunca viu). Sintéticos muito mais perto do treino que a validação = cópia.
  3. Classificador da linha de base (results/linha_base/expiracao_seed42): p(vias
     aéreas) nos sintéticos de cada classe. Se a GAN aprendeu a condição, os
     sintéticos de vias aéreas devem ter p maior que os sintéticos normais.
  4. Efeito da resolução: as imagens da GAN são 128x128 (mais borradas que as
     reais 512 -> 224). Mede quanto só o borrão (512 -> 128 -> 224) muda a p do
     classificador nas reais da validação (risco de atalho "borrado = sintético").
"""

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from src import config
from src.dados import carregar_indice, filtrar, transform_avaliacao
from src.gan import Gerador, carregar_imagens, gerar
from src.modelos import criar_mobilenetv2

FASE = "expiracao"


@torch.no_grad()
def features_e_probs(imagens_pil, modelo_cls, extrator):
    """features ImageNet (1280-d, média espacial) e p(classe 1) do classificador."""
    t = transform_avaliacao()
    feats, probs = [], []
    for i in range(0, len(imagens_pil), 64):
        x = torch.stack([t(im) for im in imagens_pil[i:i + 64]])
        feats.append(extrator(x).mean(dim=[2, 3]))
        probs.append(torch.softmax(modelo_cls(x), 1)[:, 1])
    return torch.cat(feats).numpy(), torch.cat(probs).numpy()


def kid(a, b, n_sub=50, tam_sub=100, seed=0):
    """KID não-viesado (kernel polinomial cúbico), média ± dp sobre subconjuntos."""
    rng = np.random.default_rng(seed)
    d = a.shape[1]
    m = min(tam_sub, len(a), len(b))
    valores = []
    for _ in range(n_sub):
        x = a[rng.choice(len(a), m, replace=False)]
        y = b[rng.choice(len(b), m, replace=False)]
        kxx = (x @ x.T / d + 1) ** 3
        kyy = (y @ y.T / d + 1) ** 3
        kxy = (x @ y.T / d + 1) ** 3
        valores.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
                       - 2 * kxy.mean())
    return float(np.mean(valores)), float(np.std(valores))


def dist_vizinho(consulta, base):
    """Distância cosseno ao vizinho mais próximo (e o índice dele)."""
    q = consulta / np.linalg.norm(consulta, axis=1, keepdims=True)
    b = base / np.linalg.norm(base, axis=1, keepdims=True)
    sim = q @ b.T
    return 1 - sim.max(1), sim.argmax(1)


def para_pil(arr):
    return Image.fromarray(np.asarray(arr, dtype=np.uint8), mode="L")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--nome", default="expiracao_128")
    p.add_argument("--n", type=int, default=1000, help="imagens por classe")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--classificador", default="results/linha_base/expiracao_seed42/modelo.pt")
    args = p.parse_args()

    pasta_gan = config.RESULTS_DIR / "gan" / args.nome
    estado = torch.load(pasta_gan / "gan.pt", weights_only=False)
    a = estado["args"]
    classes = config.CLASSES_POR_FASE[FASE]
    G = Gerador(a["tamanho"], 128, len(classes), a["base"])
    G.load_state_dict(estado["G_ema"])

    # 1) gerar e salvar
    sinteticos = {}
    for c, classe in enumerate(classes):
        imgs = gerar(G, args.n, c, seed=args.seed + c)
        sinteticos[classe] = imgs
        pasta = config.DATA_DIR / "sintetico" / args.nome / classe
        pasta.mkdir(parents=True, exist_ok=True)
        for velho in pasta.glob("*.png"):
            velho.unlink()
        for i, img in enumerate(imgs):
            para_pil(img).save(pasta / f"gan_{i:05d}.png")
        print(f"{len(imgs)} imagens de {classe} em {pasta.relative_to(config.ROOT)}")

    # reais na mesma resolução da GAN (treino e validação), e na resolução original
    registros = filtrar(carregar_indice(), fase=FASE)
    reais, reais_orig = {}, {}
    for conjunto in ("treino", "validacao"):
        for classe in classes:
            regs = [r for r in registros if r.conjunto == conjunto and r.classe == classe]
            x = carregar_imagens(regs, a["tamanho"])
            reais[(conjunto, classe)] = ((x[:, 0] + 1) * 127.5).round().clamp(0, 255).byte().numpy()
            if conjunto == "validacao":
                reais_orig[classe] = [Image.open(r.path).convert("L") for r in regs]

    # 2) features e probabilidades
    modelo = criar_mobilenetv2(len(classes))
    modelo.load_state_dict(torch.load(config.ROOT / args.classificador, weights_only=True))
    modelo.eval()
    extrator = criar_mobilenetv2(len(classes)).features.eval()  # ImageNet puro
    F, P = {}, {}
    for chave, arr in [*(((("gan", c)), sinteticos[c]) for c in classes), *reais.items()]:
        F[chave], P[chave] = features_e_probs([para_pil(im) for im in arr], modelo, extrator)
    for c in classes:
        _, P[("val_orig", c)] = features_e_probs(reais_orig[c], modelo, extrator)

    va, nl = classes[1], classes[0]
    linhas = [f"AVALIAÇÃO DA GAN {args.nome} · {a['tamanho']}px · iteração {estado['iter']} · "
              f"{args.n} sintéticos por classe", ""]
    linhas.append("1) KID x 1000 (features MobileNetV2 ImageNet; menor = mais parecido) · média ± dp")
    pares = [
        (f"GAN {va}  x  treino {va}", ("gan", va), ("treino", va)),
        (f"GAN {va}  x  validação {va}", ("gan", va), ("validacao", va)),
        (f"GAN {nl}  x  treino {nl}", ("gan", nl), ("treino", nl)),
        (f"[ref] validação {va}  x  treino {va}", ("validacao", va), ("treino", va)),
        (f"[ref] treino {nl}  x  treino {va}", ("treino", nl), ("treino", va)),
        (f"[ref] GAN {va}  x  GAN {nl}", ("gan", va), ("gan", nl)),
    ]
    for nome, x, y in pares:
        m, s = kid(F[x], F[y])
        linhas.append(f"   {nome:<42} {1000 * m:8.2f} ± {1000 * s:.2f}")

    linhas += ["", f"2) Memorização: distância cosseno ao vizinho mais próximo no TREINO ({va})",
               "   (se os sintéticos ficarem bem mais perto que a validação, a GAN está copiando)"]
    base = F[("treino", va)]
    d_gan, idx_gan = dist_vizinho(F[("gan", va)], base)
    d_val, _ = dist_vizinho(F[("validacao", va)], base)
    for nome, d in (("sintéticos", d_gan), ("validação (real, nunca vista)", d_val)):
        linhas.append(f"   {nome:<32} mediana {np.median(d):.4f} · p5 {np.percentile(d, 5):.4f} · "
                      f"mín {d.min():.4f}")
    limiar = np.percentile(d_val, 5)
    linhas.append(f"   sintéticos mais perto do treino que 95% da validação: {(d_gan < limiar).mean():.1%}")
    usados = len(np.unique(idx_gan))
    linhas.append(f"   imagens de treino distintas que são vizinhas de algum sintético: {usados} de {len(base)}")

    linhas += ["", "3) p(vias aéreas) do classificador da linha de base (média · mediana · % > 0,5)"]
    for nome, chave in ((f"GAN {va}", ("gan", va)), (f"GAN {nl}", ("gan", nl)),
                        (f"treino real {va} (128px)", ("treino", va)), (f"treino real {nl} (128px)", ("treino", nl)),
                        (f"validação real {va} (128px)", ("validacao", va)),
                        (f"validação real {nl} (128px)", ("validacao", nl)),
                        (f"validação real {va} (original)", ("val_orig", va)),
                        (f"validação real {nl} (original)", ("val_orig", nl))):
        pp = P[chave]
        linhas.append(f"   {nome:<34} {pp.mean():.3f} · {np.median(pp):.3f} · {(pp > 0.5).mean():6.1%}")
    from sklearn.metrics import roc_auc_score
    auc_gan = roc_auc_score([0] * args.n + [1] * args.n, np.concatenate([P[("gan", nl)], P[("gan", va)]]))
    yv = [0] * len(P[("validacao", nl)]) + [1] * len(P[("validacao", va)])
    auc_128 = roc_auc_score(yv, np.concatenate([P[("validacao", nl)], P[("validacao", va)]]))
    auc_org = roc_auc_score(yv, np.concatenate([P[("val_orig", nl)], P[("val_orig", va)]]))
    linhas.append(f"   AUC do classificador separando GAN {va} x GAN {nl}: {auc_gan:.3f}")
    linhas += ["", "4) Efeito só da resolução (validação real): AUC original "
               f"{auc_org:.3f} · AUC passando por 128px {auc_128:.3f}"]
    texto = "\n".join(linhas)
    (pasta_gan / "avaliacao.txt").write_text(texto + "\n", encoding="utf-8")
    print(texto)

    # figuras
    rng = np.random.default_rng(0)
    k = 8
    grade = [reais[("treino", va)][rng.choice(len(reais[("treino", va)]), k, replace=False)],
             sinteticos[va][:k], reais[("treino", nl)][rng.choice(len(reais[("treino", nl)]), k, replace=False)],
             sinteticos[nl][:k]]
    rotulos = [f"real · {va}", f"GAN · {va}", f"real · {nl}", f"GAN · {nl}"]
    _figura(grade, rotulos, pasta_gan / "reais_x_sinteticos.png",
            f"Reais (treino) x sintéticos · {a['tamanho']}px · iteração {estado['iter']}")
    ordem = np.argsort(d_gan)[:: max(1, args.n // k)][:k]  # do mais perto ao mais longe
    _figura([sinteticos[va][ordem], reais[("treino", va)][idx_gan[ordem]]],
            ["sintético", "vizinho no treino"], pasta_gan / "vizinhos.png",
            "Memorização: cada sintético e a imagem de treino mais parecida (da mais perto à mais longe)",
            [f"d={d:.3f}" for d in d_gan[ordem]])


def _figura(linhas, rotulos, caminho, titulo, subtitulos=None):
    n_lin, n_col = len(linhas), len(linhas[0])
    fig, axes = plt.subplots(n_lin, n_col, figsize=(1.6 * n_col, 1.75 * n_lin + 0.4), squeeze=False)
    for i, linha in enumerate(linhas):
        for j, img in enumerate(linha):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            if subtitulos and i == 0:
                ax.set_title(subtitulos[j], fontsize=8)
        axes[i, 0].set_ylabel(rotulos[i], fontsize=9)
    fig.suptitle(titulo, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=110, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
