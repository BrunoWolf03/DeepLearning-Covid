"""Etapas 6a (diagnóstico por exame, regras) e 7 (extensão de cada padrão).

    python -m scripts.agregar_exames --parenquima linha_base --expiracao linha_base [--nome-saida X]

Usa o ENSEMBLE das seeds de cada modelo (média das probabilidades) e também cada
seed separada (para o desvio entre seeds).

Etapa 6a, por padrão (fibrose, reabsorção, vias aéreas), score por exame:
  frac_pred   fração de slices preditos com o padrão (argmax)
  frac_lim    idem com o limiar escolhido na validação (só expiração; parênquima = argmax)
  media       média da probabilidade do padrão nos slices do exame
  max         máximo da probabilidade
  top5        média das 5 maiores probabilidades
  -> AUC por exame (IC 95% por bootstrap de pacientes)
  -> decisão: limiar do score escolhido por leave-one-out nos exames (maior
     acurácia balanceada nos outros 16), aplicado ao exame deixado de fora.
Etapa 7: extensão real (fração de slices com o padrão) x estimada (frac_pred,
  frac_lim, media): erro absoluto médio, Pearson, Spearman, gráfico.

Saída: results/<nome-saida>/exames.txt, exames.csv, extensao.png
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

from src import config
from src.agregacao import PADROES, carregar, ensemble, limiar_f1, rotulos_exame

SCORES = ["frac_pred", "frac_lim", "media", "max", "top5"]
N_BOOT = 2000


def scores_paciente(pred, limiar=None):
    """{paciente: {padrão: {score: valor}}} para os padrões da fase."""
    out = {}
    for pac in np.unique(pred.paciente):
        m = pred.paciente == pac
        out[pac] = {}
        for i, c in enumerate(pred.classes):
            if c == config.NORMAL:
                continue
            p = pred.probs[m, i]
            ps = np.sort(p)[::-1]
            arg = pred.probs[m].argmax(1) == i
            lim = (p >= limiar) if limiar is not None else arg
            out[pac][c] = {"frac_pred": arg.mean(), "frac_lim": lim.mean(), "media": p.mean(),
                           "max": ps[0], "top5": ps[:5].mean()}
    return out


def auc_rapida(y, s):
    """AUC = P(score positivo > score negativo), empates valem 1/2 (igual ao sklearn)."""
    pos, neg = s[y == 1], s[y == 0]
    return ((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum()) / (len(pos) * len(neg))


def auc_bootstrap(y, s, rng):
    y, s = np.asarray(y), np.asarray(s)
    auc = roc_auc_score(y, s)
    bs = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(auc_rapida(y[i], s[i]))
    return auc, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def melhor_limiar(y, s):
    """Limiar que maximiza a acurácia balanceada (empate: o do meio)."""
    cand = np.unique(s)
    cortes = np.concatenate([[cand[0] - 1e-9], (cand[:-1] + cand[1:]) / 2, [cand[-1] + 1e-9]])
    ba = [((s[y == 1] >= t).mean() + (s[y == 0] < t).mean()) / 2 for t in cortes]
    melhores = np.flatnonzero(np.isclose(ba, max(ba)))
    return cortes[melhores[len(melhores) // 2]]


def loo(y, s):
    pred = np.zeros(len(y), dtype=int)
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        pred[i] = s[i] >= melhor_limiar(y[m], s[m])
    vp, vn = ((pred == 1) & (y == 1)).sum(), ((pred == 0) & (y == 0)).sum()
    return {"sens": vp / y.sum(), "espec": vn / (y == 0).sum(), "ba": (vp / y.sum() + vn / (y == 0).sum()) / 2,
            "pred": pred}


def analisar(modelos):
    """Calcula tudo para um dict {fase: nome}. Retorna (linhas por exame, resumo por padrão)."""
    rng = np.random.default_rng(0)
    linhas, resumo = {}, {}
    for fase, nome in modelos.items():
        val, teste = carregar(nome, fase, "validacao"), carregar(nome, fase, "teste")
        if not teste:
            raise SystemExit(f"sem predições em results/{nome}/{fase}_seed*")
        conjuntos = {"ens": (ensemble(val), ensemble(teste))}
        conjuntos.update({f"seed{t.seeds[0]}": (v, t) for v, t in zip(val, teste)})
        reais = rotulos_exame(conjuntos["ens"][1])
        for chave, (v, t) in conjuntos.items():
            limiar = limiar_f1(v.y == 1, v.probs[:, 1]) if len(t.classes) == 2 else None
            sc = scores_paciente(t, limiar)
            for padrao in [c for c in t.classes if c != config.NORMAL]:
                pacs = sorted(sc)
                y = np.array([reais[p][f"tem_{padrao}"] for p in pacs])
                frac = np.array([reais[p][f"frac_{padrao}"] for p in pacs])
                r = resumo.setdefault((padrao, chave), {"n": len(pacs), "pos": int(y.sum()), "limiar_slice": limiar})
                for s in SCORES:
                    v_s = np.array([sc[p][padrao][s] for p in pacs])
                    r[f"auc_{s}"] = auc_bootstrap(y, v_s, rng) if chave == "ens" else (roc_auc_score(y, v_s),)
                    dec = loo(y, v_s)
                    r[f"loo_{s}"] = dec
                    if s in ("frac_pred", "frac_lim", "media"):
                        r[f"ext_{s}"] = {"mae": np.abs(v_s - frac).mean(), "pearson": pearsonr(frac, v_s)[0],
                                         "spearman": spearmanr(frac, v_s)[0]}
                    if chave == "ens":
                        for p, val_s, d in zip(pacs, v_s, dec["pred"]):
                            linha = linhas.setdefault((p, padrao), {"paciente": p, "padrao": padrao,
                                                                    "tem": reais[p][f"tem_{padrao}"],
                                                                    "n_slices": reais[p]["n"],
                                                                    "n_padrao": reais[p][f"n_{padrao}"],
                                                                    "frac_real": reais[p][f"frac_{padrao}"]})
                            linha[s] = val_s
                            linha[f"loo_{s}"] = int(d)
    return linhas, resumo


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parenquima", default="linha_base")
    p.add_argument("--expiracao", default="linha_base")
    p.add_argument("--nome-saida", default="etapa6")
    a = p.parse_args()
    modelos = {"parenquima": a.parenquima, "expiracao": a.expiracao}
    saida = config.RESULTS_DIR / a.nome_saida
    saida.mkdir(parents=True, exist_ok=True)
    linhas, resumo = analisar(modelos)

    texto = [f"DIAGNÓSTICO POR EXAME (6a) E EXTENSÃO (7) · modelos {modelos}",
             "ens = média das probabilidades das seeds; seeds = média ± dp das seeds separadas",
             "AUC por exame [IC 95% bootstrap de pacientes]; LOO = limiar do score escolhido deixando o exame de fora",
             ""]
    for padrao in PADROES:
        r = resumo[(padrao, "ens")]
        seeds = [k for (pd, k) in resumo if pd == padrao and k != "ens"]
        lim = f" · limiar de slice (val) {r['limiar_slice']:.3f}" if r["limiar_slice"] is not None else ""
        texto.append(f"== {padrao}: {r['pos']} de {r['n']} exames com o padrão{lim}")
        texto.append(f"  {'score':<10}{'AUC ens [IC95]':>22}{'AUC seeds':>16}{'LOO sens':>10}{'espec':>7}{'bal.':>7}"
                     f"{'MAE ext':>9}{'Pearson':>9}{'Spearman':>10}")
        for s in SCORES:
            auc, lo, hi = r[f"auc_{s}"]
            a_s = np.array([resumo[(padrao, k)][f"auc_{s}"][0] for k in seeds])
            d = r[f"loo_{s}"]
            ext = r.get(f"ext_{s}")
            e = f"{ext['mae']:>9.3f}{ext['pearson']:>9.2f}{ext['spearman']:>10.2f}" if ext else ""
            texto.append(f"  {s:<10}{auc:>8.3f} [{lo:.2f}-{hi:.2f}]{a_s.mean():>9.3f}±{a_s.std(ddof=1) if len(a_s) > 1 else 0:.3f}"
                         f"{d['sens']:>10.2f}{d['espec']:>7.2f}{d['ba']:>7.2f}{e}")
        texto.append("")
    texto.append("POR EXAME (ens): padrão · real (n slices / fração) · scores · decisão LOO de frac_lim e top5")
    for (pac, padrao), l in sorted(linhas.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        texto.append(f"  {padrao:<12}{pac}  tem {l['tem']}  {l['n_padrao']:>3}/{l['n_slices']:<4} ({l['frac_real']:.2f})  "
                     f"frac_pred {l['frac_pred']:.2f} · frac_lim {l['frac_lim']:.2f} · media {l['media']:.2f} · "
                     f"top5 {l['top5']:.2f}  ->  LOO frac_lim {l['loo_frac_lim']} · top5 {l['loo_top5']}")
    (saida / "exames.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto))
    with open(saida / "exames.csv", "w", newline="", encoding="utf-8") as f:
        campos = list(next(iter(linhas.values())))
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas.values())

    # Etapa 7: extensão real x estimada
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, padrao in zip(axes, PADROES):
        ls = [l for (_, pd), l in linhas.items() if pd == padrao]
        x = np.array([l["frac_real"] for l in ls])
        lim = max(x.max(), max(max(l["frac_pred"], l["frac_lim"]) for l in ls)) * 1.08 + 0.01
        ax.plot([0, lim], [0, lim], color="#8f8e89", lw=1, ls="--")
        for s, cor in (("frac_pred", "#2a78d6"), ("frac_lim", "#eb6834"), ("media", "#1baf7a")):
            if s == "frac_lim" and PADROES[padrao] == "parenquima":
                continue
            ext = resumo[(padrao, "ens")][f"ext_{s}"]
            ax.scatter(x, [l[s] for l in ls], s=30, color=cor, edgecolor="white", lw=1, zorder=3,
                       label=f"{s} (MAE {ext['mae']:.2f}, r {ext['pearson']:.2f})")
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_xlabel("extensão real (fração de slices)", fontsize=9)
        ax.set_ylabel("extensão estimada", fontsize=9)
        ax.set_title(padrao, loc="left", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Etapa 7 · extensão por exame (17 pacientes do teste)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(saida / "extensao.png", dpi=130, facecolor="white")


if __name__ == "__main__":
    main()
