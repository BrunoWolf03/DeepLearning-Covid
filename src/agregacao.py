"""Predições salvas, ajuste de prior/limiar e agregação slice -> exame.

As predições vêm de results/<nome>/<fase>_seed<N>/predicoes_{validacao,teste}.csv
(scripts/treinar_linha_base.py). Nada aqui retreina rede.

Ajuste de prior (Saerens et al., 2002): o treino é quase balanceado, mas o exame
completo é dominado por normal+outros. Se o modelo estima p_treino(c|x), então
p_novo(c|x) ∝ p_treino(c|x) · π_novo(c) / π_treino(c). O π_novo do teste é
estimado por EM só com as probabilidades do teste (sem rótulos).
"""

import csv
import json
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from src import config

PADROES = {"fibrose": "parenquima", "reabsorção": "parenquima", "vias aéreas": "expiracao"}


@dataclass
class Predicoes:
    """Predições de um modelo (uma seed, ou o ensemble de várias) numa fase e conjunto."""
    fase: str
    classes: list
    paciente: np.ndarray        # str
    ordem_z: np.ndarray         # int
    uid: np.ndarray             # str
    y: np.ndarray               # índice da classe real
    probs: np.ndarray           # [N, C]
    prior_treino: np.ndarray    # [C]
    seeds: list = field(default_factory=list)

    def subconjunto(self, mascara):
        return Predicoes(self.fase, self.classes, self.paciente[mascara], self.ordem_z[mascara],
                         self.uid[mascara], self.y[mascara], self.probs[mascara], self.prior_treino, self.seeds)


def pastas_seeds(nome, fase):
    pastas = sorted((config.RESULTS_DIR / nome).glob(f"{fase}_seed*"))
    return [p for p in pastas if (p / "metricas.json").exists()]


def ler_predicoes(pasta, conjunto):
    cfg = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    classes = cfg["classes"]
    cont = cfg["contagem"]["treino"]
    prior = np.array([cont.get(c, 0) for c in classes], dtype=float)
    if cfg.get("sampler") or cfg.get("perda") in ("pesos", "focal_pesos"):
        prior = np.ones(len(classes))  # sampler/pesos: o prior efetivo do treino é uniforme
    with open(pasta / f"predicoes_{conjunto}.csv", encoding="utf-8") as f:
        linhas = list(csv.DictReader(f))
    idx = {c: i for i, c in enumerate(classes)}
    return Predicoes(
        fase=linhas[0]["fase"], classes=classes,
        paciente=np.array([l["paciente"] for l in linhas]),
        ordem_z=np.array([int(l["ordem_z"]) for l in linhas]),
        uid=np.array([l["uid"] for l in linhas]),
        y=np.array([idx[l["classe_real"]] for l in linhas]),
        probs=np.array([[float(l[f"p_{c}"]) for c in classes] for l in linhas]),
        prior_treino=prior / prior.sum(),
        seeds=[int(pasta.name.rsplit("seed", 1)[1])],
    )


def carregar(nome, fase, conjunto="teste"):
    """Lista de Predicoes, uma por seed."""
    return [ler_predicoes(p, conjunto) for p in pastas_seeds(nome, fase)]


def ensemble(lista):
    """Média das probabilidades das seeds (mesmos slices, mesma ordem por uid)."""
    base = lista[0]
    ordem = np.argsort(base.uid)
    probs = []
    for p in lista:
        o = np.argsort(p.uid)
        assert (p.uid[o] == base.uid[ordem]).all()
        probs.append(p.probs[o])
    return Predicoes(base.fase, base.classes, base.paciente[ordem], base.ordem_z[ordem], base.uid[ordem],
                     base.y[ordem], np.mean(probs, 0), np.mean([p.prior_treino for p in lista], 0),
                     [s for p in lista for s in p.seeds])


# ------------------------------------------------------------------ prior / limiar

def ajustar_prior(probs, prior_treino, prior_novo):
    w = np.asarray(prior_novo) / np.asarray(prior_treino)
    q = probs * w
    return q / q.sum(1, keepdims=True)


def em_prior(probs, prior_treino, iters=200, tol=1e-7):
    """Saerens et al. (2002): estima o prior do conjunto novo sem rótulos. Retorna (prior, probs ajustadas)."""
    prior = np.asarray(prior_treino, dtype=float).copy()
    for _ in range(iters):
        q = ajustar_prior(probs, prior_treino, prior)
        novo = q.mean(0)
        if np.abs(novo - prior).max() < tol:
            prior = novo
            break
        prior = novo
    return prior, ajustar_prior(probs, prior_treino, prior)


def limiar_f1(y_bin, score):
    """Limiar que maximiza o F1 da classe positiva."""
    melhores = (0.5, -1)
    for t in np.unique(score):
        pred = score >= t
        vp = (pred & y_bin).sum()
        f1 = 2 * vp / (pred.sum() + y_bin.sum()) if (pred.sum() + y_bin.sum()) else 0
        if f1 > melhores[1]:
            melhores = (float(t), f1)
    return melhores[0]


# ------------------------------------------------------------------ exame

def rotulos_exame(pred: Predicoes):
    """Por paciente: n de slices, n e fração real de cada classe de doença."""
    saida = {}
    for pac in np.unique(pred.paciente):
        m = pred.paciente == pac
        d = {"n": int(m.sum())}
        for i, c in enumerate(pred.classes):
            if c == config.NORMAL:
                continue
            d[f"n_{c}"] = int((pred.y[m] == i).sum())
            d[f"frac_{c}"] = d[f"n_{c}"] / d["n"]
            d[f"tem_{c}"] = int(d[f"n_{c}"] > 0)
        saida[pac] = d
    return saida


def scores_exame(pred: Predicoes, probs=None, k=5):
    """Scores por exame e padrão: fração de slices preditos (argmax), máximo e média top-k da probabilidade."""
    probs = pred.probs if probs is None else probs
    arg = probs.argmax(1)
    saida = defaultdict(dict)
    for pac in np.unique(pred.paciente):
        m = pred.paciente == pac
        for i, c in enumerate(pred.classes):
            if c == config.NORMAL:
                continue
            p = np.sort(probs[m, i])[::-1]
            saida[pac][f"frac_pred_{c}"] = float((arg[m] == i).mean())
            saida[pac][f"media_{c}"] = float(p.mean())
            saida[pac][f"max_{c}"] = float(p[0])
            saida[pac][f"top{k}_{c}"] = float(p[:k].mean())
    return dict(saida)
