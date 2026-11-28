"""Compara os braços do experimento da GAN (fase de expiração), média ± dp entre seeds.

Braços (pastas em results/):
    linha_base     treino original (175 vias aéreas, 781 normais)
    replicar600    + 600 CÓPIAS das vias aéreas reais (controle: mesmo nº e mesma
                   proporção de classes que o braço da GAN, sem imagem nova)
    gan600         + 600 vias aéreas SINTÉTICAS da GAN

Uso:  python -m scripts.comparar_reforco [--bracos linha_base replicar600 gan600]
Saída: results/gan/comparacao.txt e results/gan/comparacao.png

Métricas no TESTE (17 pacientes, 755 slices, 49 de vias aéreas):
  AUC e AUPRC (não dependem do limiar; AUPRC é a mais informativa com 6% positivos)
  sensibilidade, precisão e F1 de vias aéreas no argmax (dependem da proporção
  de classes no treino: os braços com +600 têm treino balanceado, por isso o
  controle replicar600 é a comparação justa para a GAN)
  sensibilidade com especificidade fixada em 90% (limiar escolhido no próprio
  teste; só para comparar os braços no mesmo ponto de operação)
"""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config

FASE = "expiracao"
RARA = "vias aéreas"


def metricas_braco(nome):
    linhas = []
    for pasta in sorted((config.RESULTS_DIR / nome).glob(f"{FASE}_seed*")):
        if not (pasta / "metricas.json").exists():
            continue
        m = json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))
        with open(pasta / "predicoes_teste.csv", encoding="utf-8") as f:
            pred = list(csv.DictReader(f))
        y = np.array([r["classe_real"] == RARA for r in pred], dtype=int)
        p = np.array([float(r[f"p_{RARA}"]) for r in pred])
        limiar90 = np.quantile(p[y == 0], 0.90)
        t, v = m["teste"]["por_classe"][RARA], m["validacao"]
        linhas.append({
            "seed": int(pasta.name.rsplit("seed", 1)[1]),
            "melhor_epoca": m["melhor_epoca"],
            "auc_val": v["auc_macro"],
            "auc": roc_auc_score(y, p),
            "auprc": average_precision_score(y, p),
            "sens": t["sensibilidade"],
            "prec": t["precisao"],
            "f1": t["f1"],
            "f1_macro": m["teste"]["f1_macro"],
            "sens_espec90": float((p[y == 1] > limiar90).mean()),
            "mediana_pct_paciente": float(np.median([q["pct_corretos"] for q in m["teste_por_paciente"]])),
        })
    return linhas


ROTULOS = {"auc_val": "AUC validação", "auc": "AUC teste", "auprc": "AUPRC teste",
           "sens": "sens. vias aéreas", "prec": "prec. vias aéreas", "f1": "F1 vias aéreas",
           "f1_macro": "F1 macro teste", "sens_espec90": "sens. @ espec. 90%",
           "mediana_pct_paciente": "mediana % corretos/paciente", "melhor_epoca": "melhor época"}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bracos", nargs="+", default=["linha_base", "replicar600", "gan600"])
    p.add_argument("--saida", default="gan", help="pasta em results/ para comparacao.txt/.png")
    p.add_argument("--titulo", default="REFORÇO DE VIAS AÉREAS")
    args = p.parse_args()
    dados = {b: metricas_braco(b) for b in args.bracos}

    texto = [f"COMPARAÇÃO · {args.titulo} (fase {FASE}) · média ± dp entre seeds", "",
             "prevalência de vias aéreas no teste: 49/755 = 0,065 (AUPRC de um modelo aleatório)", ""]
    cab = f"{'métrica':<30}" + "".join(f"{b.split('/')[-1]:>22}" for b in args.bracos)
    texto += [cab, "-" * len(cab)]
    for chave, rotulo in ROTULOS.items():
        celulas = []
        for b in args.bracos:
            v = np.array([linha[chave] for linha in dados[b]], dtype=float)
            celulas.append(f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f} (n={len(v)})"
                           if len(v) else "-")
        texto.append(f"{rotulo:<30}" + "".join(f"{c:>22}" for c in celulas))
    texto += ["", "por seed:"]
    for b in args.bracos:
        for linha in dados[b]:
            texto.append(f"  {b.split('/')[-1]:<14} seed {linha['seed']:>3}  " + " · ".join(
                f"{k} {linha[k]:.3f}" for k in ("auc_val", "auc", "auprc", "sens", "prec", "f1")))
    saida = config.RESULTS_DIR / args.saida
    saida.mkdir(parents=True, exist_ok=True)
    (saida / "comparacao.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto))

    # figura: um painel por métrica, pontos = seeds, traço = média
    chaves = ["auc_val", "auc", "auprc", "sens_espec90", "f1"]
    fig, axes = plt.subplots(1, len(chaves), figsize=(2.6 * len(chaves), 3.4), sharey=False)
    for ax, chave in zip(axes, chaves):
        for i, b in enumerate(args.bracos):
            v = np.array([linha[chave] for linha in dados[b]], dtype=float)
            if not len(v):
                continue
            jitter = np.linspace(-0.08, 0.08, len(v)) if len(v) > 1 else [0]
            ax.scatter(i + np.asarray(jitter), v, s=36, color="#2a78d6", edgecolor="white", lw=1.5, zorder=3)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color="#0b0b0b", lw=2, zorder=4)
        ax.set_xticks(range(len(args.bracos)), [b.split("/")[-1] for b in args.bracos], fontsize=8, rotation=20)
        ax.set_title(ROTULOS[chave], loc="left", fontsize=10)
        ax.grid(axis="y", color="#e4e3df", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", labelsize=8)
        ax.set_xlim(-0.5, len(args.bracos) - 0.5)
    fig.suptitle("Expiração · vias aéreas · pontos = seeds, traço = média", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(saida / "comparacao.png", dpi=130, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
