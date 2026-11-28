"""Etapa 5: ajuste de limiar/prior sobre predições já salvas (sem retreinar).

    python -m scripts.ajustar_limiar --fase expiracao --nomes linha_base etapa5/pesos
    python -m scripts.ajustar_limiar --fase parenquima --nomes linha_base

Regras de decisão comparadas, no TESTE:
  argmax        classe de maior probabilidade (o que treinar_linha_base reporta)
  limiar_val    (só binário) limiar da classe rara que maximiza o F1 na VALIDAÇÃO
  em            prior do teste estimado por EM SEM rótulos (Saerens 2002) + argmax
  oraculo       prior verdadeiro do teste + argmax (só referência: usa os rótulos)
Saída: results/etapa5/limiar_<fase>.txt
"""

import argparse

import numpy as np
from sklearn.metrics import f1_score

from src import config
from src.agregacao import ajustar_prior, carregar, em_prior, ensemble, limiar_f1

REGRAS = ["argmax", "limiar_val", "em", "oraculo"]


def decidir(val, teste):
    """{regra: (pred, prior estimado ou None)}"""
    C = len(teste.classes)
    out = {"argmax": (teste.probs.argmax(1), None)}
    if C == 2:
        t = limiar_f1(val.y == 1, val.probs[:, 1])
        out["limiar_val"] = ((teste.probs[:, 1] >= t).astype(int), None)
    prior, q = em_prior(teste.probs, teste.prior_treino)
    out["em"] = (q.argmax(1), prior)
    real = np.bincount(teste.y, minlength=C) / len(teste.y)
    out["oraculo"] = (ajustar_prior(teste.probs, teste.prior_treino, real).argmax(1), real)
    return out


def metricas(y, pred, classes):
    d = {"f1_macro": f1_score(y, pred, average="macro", labels=range(len(classes)), zero_division=0)}
    for i, c in enumerate(classes):
        if c == config.NORMAL:
            continue
        vp = ((pred == i) & (y == i)).sum()
        d[f"sens_{c}"] = vp / max((y == i).sum(), 1)
        d[f"prec_{c}"] = vp / (pred == i).sum() if (pred == i).sum() else 0.0
        d[f"f1_{c}"] = 2 * vp / ((pred == i).sum() + (y == i).sum())
        d[f"frac_pred_{c}"] = (pred == i).mean()
    return d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fase", required=True, choices=config.FASES)
    p.add_argument("--nomes", nargs="+", required=True)
    a = p.parse_args()
    saida = config.RESULTS_DIR / "etapa5"
    saida.mkdir(parents=True, exist_ok=True)

    texto = [f"AJUSTE DE LIMIAR / PRIOR · fase {a.fase} · teste · média ± dp entre seeds "
             f"(ens = média das probabilidades das seeds)", ""]
    for nome in a.nomes:
        vals, testes = carregar(nome, a.fase, "validacao"), carregar(nome, a.fase, "teste")
        if not testes:
            continue
        classes = testes[0].classes
        real = np.bincount(testes[0].y, minlength=len(classes)) / len(testes[0].y)
        por_regra = {r: [] for r in REGRAS}
        priores = []
        for v, t in zip(vals, testes):
            dec = decidir(v, t)
            priores.append(dec["em"][1])
            for r, (pred, _) in dec.items():
                por_regra[r].append(metricas(t.y, pred, classes))
        ens = decidir(ensemble(vals), ensemble(testes))
        chaves = list(por_regra["argmax"][0])
        texto.append(f"== {nome} ({len(testes)} seeds) · prior treino {np.round(testes[0].prior_treino, 3).tolist()} "
                     f"· prior teste real {np.round(real, 3).tolist()} · EM estimou "
                     f"{np.round(np.mean(priores, 0), 3).tolist()}")
        texto.append(f"  {'regra':<11}" + "".join(f"{k:>24}" for k in chaves))
        for r in REGRAS:
            if not por_regra[r]:
                continue
            cel = []
            for k in chaves:
                v = np.array([m[k] for m in por_regra[r]])
                e = metricas(ensemble(testes).y, ens[r][0], classes)[k]
                cel.append(f"{v.mean():.3f}±{v.std(ddof=1) if len(v) > 1 else 0:.3f} ens {e:.3f}")
            texto.append(f"  {r:<11}" + "".join(f"{c:>24}" for c in cel))
        texto.append("")
    (saida / f"limiar_{a.fase}.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto))


if __name__ == "__main__":
    main()
