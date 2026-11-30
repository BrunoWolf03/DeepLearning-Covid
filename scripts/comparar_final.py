"""Comparação PAREADA de dois modelos finais da mesma fase no teste (17 pacientes).

    python -m scripts.comparar_final --fase expiracao --novo contexto25d/recorte \
        --base etapa5/pesos linha_base pulmao_recorte contexto25d --saida final_25d_recorte

Os dois ensembles são avaliados nos MESMOS slices; cada reamostragem bootstrap sorteia
pacientes uma vez e calcula as métricas dos dois modelos nela, então o IC é da
DIFERENÇA (novo - base), não de cada modelo separado. P(Δ>0) = fração das
reamostragens em que o novo é melhor. Limiar de decisão = F1 máx. na validação de
cada modelo (como em avaliacao_final.py). Só para fases binárias (expiração).

Saída: results/<saida>/comparacao_pareada_<fase>.txt
"""

import argparse
import csv

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src import config
from src.agregacao import carregar, ensemble, limiar_f1

N_BOOT = 2000


def preparar(nome, fase):
    val, teste = ensemble(carregar(nome, fase, "validacao")), ensemble(carregar(nome, fase, "teste"))
    return teste, limiar_f1(val.y == 1, val.probs[:, 1])


def metricas(y, p, lim, pulmao, pac):
    """Métricas de slice e de exame para um vetor de probabilidades da classe rara."""
    yhat = p >= lim
    d = {"auc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
         "f1_macro_argmax": f1_score(y, p >= 0.5, average="macro", zero_division=0),
         "f1_macro_lim": f1_score(y, yhat, average="macro", zero_division=0),
         "f1_rara_lim": f1_score(y, yhat, zero_division=0),
         "sens_lim": yhat[y].mean() if y.any() else np.nan,
         "espec_lim": (~yhat[~y]).mean()}
    com = pulmao >= 0.01
    d["auc_com_pulmao"] = roc_auc_score(y[com], p[com]) if 0 < y[com].sum() < com.sum() else np.nan
    d["fp_normal_com_pulmao"] = yhat[~y & com].mean()
    # exame: score = média das 5 maiores probabilidades; positivo = tem algum slice de vias aéreas
    pacs = np.unique(pac)
    ye = np.array([y[pac == q].any() for q in pacs])
    se = np.array([np.sort(p[pac == q])[::-1][:5].mean() for q in pacs])
    d["auc_exame_top5"] = roc_auc_score(ye, se) if 0 < ye.sum() < len(ye) else np.nan
    return d


def main():
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--fase", default="expiracao")
    ap.add_argument("--novo", required=True)
    ap.add_argument("--base", nargs="+", required=True)
    ap.add_argument("--saida", default="final")
    a = ap.parse_args()

    with open(config.RESULTS_DIR / "intensidade" / "intensidade_slices.csv", encoding="utf-8") as f:
        frac = {l["uid"]: float(l["frac_pulmao"]) for l in csv.DictReader(f)}
    novo, lim_novo = preparar(a.novo, a.fase)
    assert len(novo.classes) == 2, "só fases binárias"
    y, pac = novo.y == 1, novo.paciente
    pulmao = np.array([frac[u] for u in novo.uid])
    pacs = np.unique(pac)
    idx = {q: np.flatnonzero(pac == q) for q in pacs}
    rng = np.random.default_rng(0)
    amostras = [np.concatenate([idx[q] for q in rng.choice(pacs, len(pacs))]) for _ in range(N_BOOT)]

    txt = [f"COMPARAÇÃO PAREADA · fase {a.fase} · teste = {len(pacs)} pacientes, {len(y)} slices "
           f"({y.sum()} de vias aéreas)",
           f"novo = {a.novo} (ensemble, limiar da validação {lim_novo:.3f})",
           f"Δ = novo - base · IC 95% e P(melhora) por bootstrap PAREADO de pacientes ({N_BOOT} reamostragens)",
           "exame: AUC por exame do score top5; só 4 exames positivos, IC muito largo", ""]
    for nome in a.base:
        base, lim_base = preparar(nome, a.fase)
        assert (base.uid == novo.uid).all()
        txt.append(f"== base = {nome} (limiar da validação {lim_base:.3f})")
        txt.append(f"  {'métrica':<22}{'base':>8}{'novo':>8}{'Δ':>9}   IC 95% de Δ        P(melhora)")
        m_b = metricas(y, base.probs[:, 1], lim_base, pulmao, pac)
        m_n = metricas(y, novo.probs[:, 1], lim_novo, pulmao, pac)
        deltas = {k: [] for k in m_n}
        for s in amostras:
            if not 0 < y[s].sum() < len(s):
                continue
            mb = metricas(y[s], base.probs[s, 1], lim_base, pulmao[s], pac[s])
            mn = metricas(y[s], novo.probs[s, 1], lim_novo, pulmao[s], pac[s])
            for k in deltas:
                deltas[k].append(mn[k] - mb[k])
        for k in m_n:
            d = np.array(deltas[k], dtype=float)
            d = d[~np.isnan(d)]
            # FP em normais: menor é melhor, então P(melhora) = P(Δ<0)
            melhor = (d < 0).mean() if k.startswith("fp_") else (d > 0).mean()
            txt.append(f"  {k:<22}{m_b[k]:>8.3f}{m_n[k]:>8.3f}{m_n[k] - m_b[k]:>+9.3f}   "
                       f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]   {melhor:.2f}")
        # por paciente: acerto de slices com o limiar de cada modelo
        txt.append("  por paciente: % slices corretos  base -> novo")
        for q in pacs:
            m = pac == q
            ab = ((base.probs[m, 1] >= lim_base) == y[m]).mean()
            an = ((novo.probs[m, 1] >= lim_novo) == y[m]).mean()
            txt.append(f"    {q}  {ab:6.1%} -> {an:6.1%}  ({an - ab:+.1%})  vias aéreas reais {y[m].sum()}")
        txt.append("")
    txt.append("P(melhora): fração das reamostragens em que o novo é melhor (para fp_*, em que o FP do novo é MENOR).")
    saida = config.RESULTS_DIR / a.saida / f"comparacao_pareada_{a.fase}.txt"
    saida.write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


if __name__ == "__main__":
    main()
