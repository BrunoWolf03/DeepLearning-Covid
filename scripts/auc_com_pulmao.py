"""AUC de slices no teste restrita a slices COM pulmão, para vários modelos (experimento 28/11).

    python -m scripts.auc_com_pulmao --bracos linha_base pulmao_recorte pulmao_mascara
    python -m scripts.auc_com_pulmao --bracos linha_base contexto25d --saida contexto25d

Dois critérios de "tem pulmão": frac_pulmao >= 1% (limiar, results/intensidade) e a
máscara morfológica (results/pulmao/area_pulmao.csv). Ensemble das seeds; IC 95% por
bootstrap de pacientes. Saída: results/<saida>/auc_com_pulmao.txt (padrão: pulmao).
Braços sem predições numa fase (ex.: só expiração) são pulados nessa fase.
"""
import argparse
import csv

import numpy as np

from src import config
from src.agregacao import carregar, ensemble
from scripts.agregar_exames import auc_rapida


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bracos", nargs="+", default=["linha_base", "pulmao_recorte", "pulmao_mascara"])
    p.add_argument("--saida", default="pulmao", help="pasta em results/")
    a = p.parse_args()
    with open(config.RESULTS_DIR / "intensidade" / "intensidade_slices.csv", encoding="utf-8") as f:
        lim = {l["uid"]: float(l["frac_pulmao"]) >= 0.01 for l in csv.DictReader(f)}
    with open(config.RESULTS_DIR / "pulmao" / "area_pulmao.csv", encoding="utf-8") as f:
        mor = {l["uid"]: l["tem_pulmao"] == "True" for l in csv.DictReader(f)}
    rng = np.random.default_rng(0)
    txt = ["AUC DE SLICES NO TESTE · ensemble das seeds · [IC 95% bootstrap de pacientes]",
           "todos = todos os slices · lim = só frac_pulmao>=1% · máscara = só slices com máscara de pulmão", ""]
    for fase in config.FASES:
        classes = config.CLASSES_POR_FASE[fase]
        for nome in a.bracos:
            lista = carregar(nome, fase, "teste")
            if not lista:
                continue
            e = ensemble(lista)
            pacs = np.unique(e.paciente)
            idx = {pc: np.flatnonzero(e.paciente == pc) for pc in pacs}
            sels = {"todos": np.ones(len(e.y), bool), "lim": np.array([lim[u] for u in e.uid]),
                    "máscara": np.array([mor[u] for u in e.uid])}
            for i, c in enumerate(classes):
                if c == config.NORMAL:
                    continue
                partes = []
                for rot, m in sels.items():
                    y, s = (e.y == i)[m], e.probs[m, i]
                    boot = []
                    for _ in range(1000):
                        b = np.concatenate([idx[pc] for pc in rng.choice(pacs, len(pacs))])
                        bm = b[m[b]]
                        yb = (e.y[bm] == i)
                        if 0 < yb.sum() < len(yb):
                            boot.append(auc_rapida(yb, e.probs[bm, i]))
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    partes.append(f"{rot} {auc_rapida(y, s):.3f} [{lo:.2f}-{hi:.2f}]")
                txt.append(f"{fase:<11}{c:<13}{nome:<20}" + " · ".join(partes))
        txt.append("")
    (config.RESULTS_DIR / a.saida / "auc_com_pulmao.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
