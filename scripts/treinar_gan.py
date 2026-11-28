"""Treina a GAN condicional da fase de expiração (só slices do conjunto "treino").

Uso (na raiz do projeto):
    python -m scripts.treinar_gan                       # 128x128, padrão
    python -m scripts.treinar_gan --iters 200 --nome gan_fumaca   # teste rápido
    python -m scripts.treinar_gan --continuar           # retoma do último checkpoint

Saída em results/gan/<nome>/:
    config.json, log.txt, historico.csv, amostras_<iter>.png (z fixo),
    reais.png (amostra das imagens de treino na mesma resolução),
    gan.pt (checkpoint, fora do git)
"""

import argparse
import json
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src import config
from src.avaliacao import salvar_csv
from src.dados import carregar_indice, filtrar
from src.gan import TreinadorGAN, carregar_imagens

FASE = "expiracao"


def grade(imagens, titulos_linha, caminho, titulo):
    """imagens: lista de linhas, cada linha um array [k, H, W] em [-1, 1] ou uint8."""
    n_lin, n_col = len(imagens), len(imagens[0])
    fig, axes = plt.subplots(n_lin, n_col, figsize=(1.6 * n_col, 1.7 * n_lin + 0.4), squeeze=False)
    for i, linha in enumerate(imagens):
        for j, img in enumerate(linha):
            img = np.asarray(img, dtype=np.float32)
            if img.min() < 0:
                img = (img + 1) * 127.5
            axes[i, j].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
        axes[i, 0].set_ylabel(titulos_linha[i], fontsize=9)
    fig.suptitle(titulo, fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=110, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="GAN condicional (expiração) para gerar vias aéreas.")
    p.add_argument("--nome", default="expiracao_128")
    p.add_argument("--tamanho", type=int, default=128)
    p.add_argument("--base", type=int, default=32, help="largura (canais) da rede")
    p.add_argument("--iters", type=int, default=6000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--a-cada", type=int, default=500, help="salva amostras e checkpoint a cada N iterações")
    p.add_argument("--continuar", action="store_true")
    args = p.parse_args()

    saida = config.RESULTS_DIR / "gan" / args.nome
    saida.mkdir(parents=True, exist_ok=True)
    arquivo_log = open(saida / "log.txt", "a" if args.continuar else "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        arquivo_log.write(msg + "\n")
        arquivo_log.flush()

    config.set_seed(args.seed)
    classes = config.CLASSES_POR_FASE[FASE]
    # SÓ o conjunto de treino (nem validação nem teste)
    registros = filtrar(carregar_indice(), fase=FASE, conjunto="treino")
    x = carregar_imagens(registros, args.tamanho)
    y = torch.tensor([classes.index(r.classe) for r in registros])
    idx_por_classe = [torch.where(y == c)[0] for c in range(len(classes))]
    log(f"GAN {args.nome} · {args.tamanho}px · base {args.base} · {len(x)} imagens de treino "
        f"({', '.join(f'{c}: {len(i)}' for c, i in zip(classes, idx_por_classe))}) · "
        f"threads {torch.get_num_threads()}")
    (saida / "config.json").write_text(json.dumps({**vars(args), "classes": classes, "fase": FASE,
                                                   "n_treino": {c: len(i) for c, i in zip(classes, idx_por_classe)}},
                                                  ensure_ascii=False, indent=2), encoding="utf-8")

    rng = np.random.default_rng(0)
    reais = [x[rng.choice(i.numpy(), 8, replace=False), 0].numpy() for i in idx_por_classe]
    grade(reais[::-1], classes[::-1], saida / "reais.png", f"reais (treino) em {args.tamanho}px")

    gan = TreinadorGAN(args.tamanho, len(classes), args.base, lr_g=args.lr, lr_d=args.lr)
    log(f"parâmetros: G {sum(p.numel() for p in gan.G.parameters()) / 1e6:.2f} M · "
        f"D {sum(p.numel() for p in gan.D.parameters()) / 1e6:.2f} M")
    historico, inicio_iter = [], 0
    ckpt = saida / "gan.pt"
    if args.continuar and ckpt.exists():
        estado = torch.load(ckpt, weights_only=False)
        gan.carregar(estado)
        historico, inicio_iter = estado["historico"], estado["iter"]
        torch.set_rng_state(estado["rng"])
        log(f"retomando da iteração {inicio_iter}")

    z_fixo = torch.randn(8, gan.z_dim, generator=torch.Generator().manual_seed(123))
    gerador_batch = torch.Generator().manual_seed(args.seed)
    metade = args.batch // 2
    acumulado, t0 = [], time.time()
    for it in range(inicio_iter + 1, args.iters + 1):
        # batch balanceado: metade de cada classe
        sel = torch.cat([i[torch.randint(len(i), (metade,), generator=gerador_batch)] for i in idx_por_classe])
        acumulado.append(gan.passo(x[sel], y[sel]))
        if it % 50 == 0:
            media = {k: float(np.mean([a[k] for a in acumulado])) for k in acumulado[0]}
            historico.append({"iter": it, **media, "segundos": time.time() - t0})
            if it % 100 == 0:
                log(f"iter {it:>6} · loss D {media['loss_d']:.3f} G {media['loss_g']:.3f} · "
                    f"D(real) {media['d_real']:+.2f} D(falso) {media['d_falso']:+.2f} · "
                    f"{(time.time() - t0) / len(acumulado):.2f} s/iter")
            acumulado, t0 = [], time.time()
        if it % args.a_cada == 0 or it == args.iters:
            with torch.no_grad():
                linhas = [gan.G_ema(z_fixo, torch.full((8,), c, dtype=torch.long))[:, 0].numpy()
                          for c in range(len(classes))]
            grade(linhas[::-1], [f"{c} (GAN)" for c in classes[::-1]], saida / f"amostras_{it:06d}.png",
                  f"GAN (EMA) · iteração {it} · mesmo z nas duas linhas")
            torch.save({**gan.estado(), "historico": historico, "iter": it, "rng": torch.get_rng_state(),
                        "args": vars(args)}, ckpt)
            if historico:
                salvar_csv(saida / "historico.csv", historico)
    log(f"fim · checkpoint em {ckpt.relative_to(config.ROOT)}")
    arquivo_log.close()


if __name__ == "__main__":
    main()
