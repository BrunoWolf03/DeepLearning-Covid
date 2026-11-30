"""Experimento A: quanto o split aleatório POR SLICE superestima o desempenho (29/11/2026).

O trabalho anterior (Cobo Chantong, 2023; Mogami et al., 2024) sorteou validação e
teste por slice (~10% cada). Slices vizinhos do mesmo exame são quase iguais, então
o teste interno fica "colado" no treino. Aqui, só com o pool data/train de cada fase:

  aleatorio  sorteio estratificado por slice
  agrupado   StratifiedGroupKFold pelos blocos de exame (coluna grupo do índice):
             cada bloco inteiro num só conjunto
Os dois splits têm EXATAMENTE as mesmas contagens por classe em treino (~80%),
validação (~10%) e teste interno (~10%): o agrupado é montado primeiro e o
aleatório sorteia, por classe, o mesmo nº de slices.

Etapas (reiniciáveis; os treinos pulam o que já tem metricas.json):
    python -m scripts.experimento_vazamento splits
    python -m scripts.experimento_vazamento treinar --fila expiracao
    python -m scripts.experimento_vazamento treinar --fila parenquima --tipos aleatorio
    python -m scripts.experimento_vazamento treinar --fila parenquima --tipos agrupado
    python -m scripts.experimento_vazamento vizinhanca
    python -m scripts.experimento_vazamento comparar

Treino = receita da linha de base (scripts/treinar_linha_base.py com --split), 3 seeds;
a época é escolhida pela AUC macro da validação do PRÓPRIO split. Cada modelo é
avaliado no teste interno e nos 17 pacientes de data/test.

Saída em results/vazamento/:
    split_<tipo>_<fase>.csv          uid, grupo, classe, conjunto (reprodução)
    <tipo>/<fase>_seed<N>/           mesma estrutura das outras pastas + predicoes_teste_interno.csv
    vizinhanca.txt/.csv              distância em z e similaridade ao treino mais parecido
    comparacao.txt/.png              tabela split x fase x teste
    pipeline_<fila>.txt              log dos treinos
"""

import argparse
import csv
import json
import sys
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader

from scripts import rodar_etapas_4_5 as base
from src import config
from src.dados import SliceDataset, carregar_indice, transform_avaliacao
from src.modelos import criar_mobilenetv2

PASTA = config.RESULTS_DIR / "vazamento"
TIPOS = ("aleatorio", "agrupado")
FRACAO = 0.10
N_BOOT = 1000
MIN_SLICES_GRUPO = 5  # % de corretos por bloco só em blocos com >= 5 slices no teste interno


def arquivo_split(tipo, fase):
    return PASTA / f"split_{tipo}_{fase}.csv"


# ------------------------------------------------------------------ splits

def _escolher_fold(rotulos, grupos, alvo_por_classe, n_splits, seed):
    """Fold do StratifiedGroupKFold cujas contagens por classe ficam mais perto do alvo
    (erro relativo máximo). Folds sem alguma classe são descartados."""
    kfold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    melhor, melhor_erro = None, float("inf")
    for _, idx in kfold.split(np.zeros(len(rotulos)), rotulos, grupos):
        cont = Counter(rotulos[i] for i in idx)
        if any(cont[c] == 0 for c in alvo_por_classe):
            continue
        erro = max(abs(cont[c] - alvo) / alvo for c, alvo in alvo_por_classe.items())
        if erro < melhor_erro:
            melhor, melhor_erro = idx, erro
    return melhor, melhor_erro


def split_agrupado(pool, seed=config.SEED):
    """teste interno e validação com ~10% de cada classe, blocos inteiros.

    Tenta as seeds seed, seed+1, ... e fica com a 1ª combinação em que as duas partes
    erram <= 35% (relativo) na contagem de cada classe; senão, a de menor erro.
    """
    rotulos = [r.classe for r in pool]
    grupos = [r.grupo for r in pool]
    total = Counter(rotulos)
    alvo = {c: FRACAO * n for c, n in total.items()}
    candidatos = []
    for s in range(seed, seed + 30):
        idx_teste, erro_t = _escolher_fold(rotulos, grupos, alvo, round(1 / FRACAO), s)
        if idx_teste is None:
            continue
        resto = np.setdiff1d(np.arange(len(pool)), idx_teste)
        idx_val, erro_v = _escolher_fold([rotulos[i] for i in resto], [grupos[i] for i in resto], alvo,
                                         round(1 / FRACAO) - 1, s)
        if idx_val is None:
            continue
        candidatos.append((max(erro_t, erro_v), s, idx_teste, resto[idx_val]))
        if max(erro_t, erro_v) <= 0.35:
            break
    erro, s, idx_teste, idx_val = min(candidatos, key=lambda c: c[0])
    conjunto = np.array(["treino"] * len(pool), dtype=object)
    conjunto[idx_teste] = "teste_interno"
    conjunto[idx_val] = "validacao"
    return list(conjunto), s, erro


def split_aleatorio(pool, conj_agrupado, seed=config.SEED):
    """Sorteio por slice com as MESMAS contagens por (classe, conjunto) do split agrupado."""
    rng = np.random.default_rng(seed)
    conjunto = np.array(["treino"] * len(pool), dtype=object)
    for c in sorted({r.classe for r in pool}):
        idx = np.array([i for i, r in enumerate(pool) if r.classe == c])
        n_t = sum(1 for i in idx if conj_agrupado[i] == "teste_interno")
        n_v = sum(1 for i in idx if conj_agrupado[i] == "validacao")
        perm = rng.permutation(idx)
        conjunto[perm[:n_t]] = "teste_interno"
        conjunto[perm[n_t:n_t + n_v]] = "validacao"
    return list(conjunto)


def cmd_splits(_args):
    PASTA.mkdir(parents=True, exist_ok=True)
    registros = carregar_indice()
    texto = ["SPLITS DO POOL data/train (treino + validação atuais), por fase", ""]
    for fase in config.FASES:
        pool = sorted([r for r in registros if r.origem == "train" and r.fase == fase], key=lambda r: r.uid)
        agr, seed_usada, erro = split_agrupado(pool)
        ale = split_aleatorio(pool, agr)
        for tipo, conj in (("agrupado", agr), ("aleatorio", ale)):
            with open(arquivo_split(tipo, fase), "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["uid", "grupo", "classe", "conjunto"])
                w.writerows((r.uid, r.grupo, r.classe, c) for r, c in zip(pool, conj))
            texto.append(f"{fase} · {tipo}" + (f" (StratifiedGroupKFold seed {seed_usada}, erro relativo máx. "
                                                f"{erro:.0%})" if tipo == "agrupado" else " (sorteio por classe, seed 42)"))
            for nome in ("treino", "validacao", "teste_interno"):
                sel = [r for r, c in zip(pool, conj) if c == nome]
                grupos = {r.grupo for r in sel}
                texto.append(f"  {nome:<14}{len(sel):>5} slices ({len(sel) / len(pool):.0%}) · {len(grupos):>2} grupos · "
                             + " · ".join(f"{k} {v}" for k, v in sorted(Counter(r.classe for r in sel).items())))
            # grupos que aparecem em mais de um conjunto
            por_grupo = {}
            for r, c in zip(pool, conj):
                por_grupo.setdefault(r.grupo, set()).add(c)
            texto.append(f"  grupos divididos entre conjuntos: {sum(len(v) > 1 for v in por_grupo.values())} "
                         f"de {len(por_grupo)}")
        texto.append("")
    (PASTA / "splits.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto))


# ------------------------------------------------------------------ treinos

def cmd_treinar(args):
    base.PASTA = PASTA
    PASTA.mkdir(parents=True, exist_ok=True)
    fila = args.fila + ("_" + "_".join(args.tipos) if args.tipos != list(TIPOS) else "")
    base.log(fila, "=== início ===")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for seed in base.SEEDS:
        for tipo in args.tipos:
            split = arquivo_split(tipo, args.fila).relative_to(config.ROOT).as_posix()
            base.treinar(fila, f"vazamento/{tipo}", args.fila, seed, ["--split", split], args.threads)
    base.log(fila, "=== fila concluída ===")


# ------------------------------------------------------------------ vizinhança

@torch.no_grad()
def features_imagenet(registros, fase):
    """GAP da MobileNetV2 ImageNet congelada (1280-d, normalizado) e pixels 64x64 (z-score)."""
    modelo = criar_mobilenetv2(2).eval()
    ds = SliceDataset(registros, fase, transform_avaliacao())
    feats, pix = [], []
    for x, _ in DataLoader(ds, batch_size=64, num_workers=0):  # 0 workers: pouca memória (roda junto com treinos)
        f = torch.nn.functional.adaptive_avg_pool2d(modelo.features(x), 1).flatten(1)
        feats.append(torch.nn.functional.normalize(f, dim=1))
        p = torch.nn.functional.interpolate(x[:, :1], size=64, mode="area").flatten(1)
        p = (p - p.mean(1, keepdim=True)) / (p.std(1, keepdim=True) + 1e-6)
        pix.append(p / np.sqrt(p.shape[1]))
    return torch.cat(feats).numpy(), torch.cat(pix).numpy()


def cmd_vizinhanca(_args):
    registros = carregar_indice()
    texto = ["DIAGNÓSTICO DE VIZINHANÇA · teste interno x treino do mesmo split",
             "dz_ordem / dz_contador: distância em z até o slice de TREINO mais próximo do mesmo grupo e fase",
             "  (ordem_z = posição entre os slices rotulados do grupo; contador = posição no tomógrafo).",
             "  'sem treino no grupo' = o bloco inteiro está fora do treino (esperado no split agrupado).",
             "sim_feat: cosseno com o slice de treino mais parecido (GAP da MobileNetV2 ImageNet, congelada)",
             "corr_pix: correlação de Pearson dos pixels (64x64) com o slice de treino mais parecido",
             "Referência: os slices de data/test (17 pacientes) contra o mesmo treino.", ""]
    linhas_csv = []
    dist = {}
    for fase in config.FASES:
        pool = [r for r in registros if r.origem == "train" and r.fase == fase]
        teste = [r for r in registros if r.origem == "test" and r.fase == fase]
        print(f"features {fase}: {len(pool) + len(teste)} slices", flush=True)
        f_all, p_all = features_imagenet(pool + teste, fase)
        pos = {r.uid: i for i, r in enumerate(pool + teste)}
        idx_teste = np.array([pos[r.uid] for r in teste])
        for tipo in TIPOS:
            with open(arquivo_split(tipo, fase), encoding="utf-8") as f:
                conj = {l["uid"]: l["conjunto"] for l in csv.DictReader(f)}
            treino = [r for r in pool if conj[r.uid] == "treino"]
            interno = [r for r in pool if conj[r.uid] == "teste_interno"]
            i_tr = np.array([pos[r.uid] for r in treino])
            i_in = np.array([pos[r.uid] for r in interno])
            sim_f = (f_all[i_in] @ f_all[i_tr].T).max(1)
            sim_p = (p_all[i_in] @ p_all[i_tr].T).max(1)
            ref_f = (f_all[idx_teste] @ f_all[i_tr].T).max(1)
            ref_p = (p_all[idx_teste] @ p_all[i_tr].T).max(1)
            tr_por_grupo = {}
            for r in treino:
                tr_por_grupo.setdefault(r.grupo, []).append(r)
            dz_o, dz_c = [], []
            for r, sf, sp in zip(interno, sim_f, sim_p):
                viz = tr_por_grupo.get(r.grupo, [])
                do = min((abs(v.ordem_z - r.ordem_z) for v in viz), default=None)
                dc = min((abs(v.contador - r.contador) for v in viz), default=None)
                dz_o.append(do)
                dz_c.append(dc)
                linhas_csv.append({"fase": fase, "split": tipo, "uid": r.uid, "grupo": r.grupo, "classe": r.classe,
                                   "dz_ordem": "" if do is None else do, "dz_contador": "" if dc is None else dc,
                                   "sim_feat": f"{sf:.4f}", "corr_pix": f"{sp:.4f}"})
            dist[(fase, tipo)] = (sim_f, ref_f)
            com = [d for d in dz_o if d is not None]
            comc = [d for d in dz_c if d is not None]
            q = lambda v: " / ".join(f"{np.percentile(v, x):.3f}" for x in (10, 50, 90))
            texto += [f"{fase} · {tipo} · teste interno {len(interno)} slices",
                      f"  sem treino no grupo: {sum(d is None for d in dz_o)} ({sum(d is None for d in dz_o) / len(dz_o):.0%})"]
            if com:
                cnt = Counter(min(d, 4) for d in com)
                texto.append(f"  dz_ordem (com treino no grupo): 1 -> {cnt[1] / len(com):.0%} · 2 -> {cnt[2] / len(com):.0%}"
                             f" · 3 -> {cnt[3] / len(com):.0%} · >=4 -> {cnt[4] / len(com):.0%} · mediana dz_contador "
                             f"{np.median(comc):.0f}")
            texto += [f"  sim_feat p10/p50/p90  teste interno {q(sim_f)}   | data/test {q(ref_f)}",
                      f"  corr_pix p10/p50/p90  teste interno {q(sim_p)}   | data/test {q(ref_p)}", ""]
    with open(PASTA / "vizinhanca.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0]))
        w.writeheader()
        w.writerows(linhas_csv)
    np.savez(PASTA / "vizinhanca_sim.npz", **{f"{f}_{t}_{k}": v for (f, t), par in dist.items()
                                               for k, v in zip(("interno", "datatest"), par)})
    (PASTA / "vizinhanca.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto))


# ------------------------------------------------------------------ comparação

def ler(pasta, conjunto, classes):
    with open(pasta / f"predicoes_{conjunto}.csv", encoding="utf-8") as f:
        linhas = sorted(csv.DictReader(f), key=lambda l: l["uid"])
    idx = {c: i for i, c in enumerate(classes)}
    unidade = np.array([l["paciente"] or l["grupo"] for l in linhas])  # teste interno: bloco de exame
    y = np.array([idx[l["classe_real"]] for l in linhas])
    probs = np.array([[float(l[f"p_{c}"]) for c in classes] for l in linhas])
    return np.array([l["uid"] for l in linhas]), unidade, y, probs


def metricas(y, probs, unidade, classes):
    pred = probs.argmax(1)
    d = {"acuracia": float((pred == y).mean()),
         "f1_macro": float(f1_score(y, pred, labels=range(len(classes)), average="macro", zero_division=0))}
    for i, c in enumerate(classes):
        d[f"auc_{c}"] = float(roc_auc_score(y == i, probs[:, i])) if 0 < (y == i).sum() < len(y) else np.nan
    rara = len(classes) - 1
    d[f"auprc_{classes[rara]}"] = float(average_precision_score(y == rara, probs[:, rara]))
    pct = []
    for u in np.unique(unidade):
        m = unidade == u
        if m.sum() >= MIN_SLICES_GRUPO:
            pct.append((pred[m] == y[m]).mean())
    d["pct_min"], d["pct_mediana"], d["pct_max"] = float(np.min(pct)), float(np.median(pct)), float(np.max(pct))
    return d


def bootstrap(y, probs, unidade, classes, rng):
    us = np.unique(unidade)
    idx = {u: np.flatnonzero(unidade == u) for u in us}
    amostras = []
    for _ in range(N_BOOT):
        b = np.concatenate([idx[u] for u in rng.choice(us, len(us))])
        if all(0 < (y[b] == i).sum() < len(b) for i in range(len(classes))):
            pb = probs[b]
            amostras.append({"auc_macro": np.mean([roc_auc_score(y[b] == i, pb[:, i]) for i in range(len(classes))]),
                             "f1_macro": f1_score(y[b], pb.argmax(1), labels=range(len(classes)), average="macro",
                                                  zero_division=0)})
    return {k: np.percentile([a[k] for a in amostras], [2.5, 97.5]) for k in amostras[0]}


def cmd_comparar(_args):
    rng = np.random.default_rng(0)
    texto = ["COMPARAÇÃO · split ALEATÓRIO por slice x AGRUPADO por bloco de exame · receita da linha de base",
             "teste interno = 10% do pool data/train (mesmo split do treino) · data/test = 17 pacientes (exames completos)",
             f"seeds = média ± dp das 3 seeds · ens = ensemble (média das probabilidades) [IC 95% bootstrap de "
             f"pacientes em data/test, de blocos no teste interno]",
             f"% corretos por unidade = por paciente (data/test) ou por bloco de exame com >= {MIN_SLICES_GRUPO} slices "
             "(teste interno). Trabalho anterior: 75,6%-100% por paciente.", ""]
    resumo = {}
    for fase in config.FASES:
        classes = config.CLASSES_POR_FASE[fase]
        chaves = ["acuracia", "f1_macro", *(f"auc_{c}" for c in classes), f"auprc_{classes[-1]}",
                  "pct_min", "pct_mediana", "pct_max"]
        texto.append(f"=== {fase}")
        for tipo in TIPOS:
            pastas = base_pastas(tipo, fase)
            if not pastas:
                texto.append(f"  {tipo}: sem resultados")
                continue
            auc_val = [ler_auc_val(p) for p in pastas]
            texto.append(f"  {tipo} ({len(pastas)} seeds) · AUC macro validação {np.mean(auc_val):.3f} ± "
                         f"{np.std(auc_val, ddof=1) if len(auc_val) > 1 else 0:.3f}")
            texto.append(f"    {'métrica':<24}{'teste interno: seeds':>22}{'ens':>8}{'data/test: seeds':>22}{'ens':>8}"
                         f"{'queda (ens)':>13}")
            por_teste = {}
            for conjunto in ("teste_interno", "teste"):
                seeds = []
                for p in pastas:
                    uid, un, y, pr = ler(p, conjunto, classes)
                    seeds.append(metricas(y, pr, un, classes))
                    seeds[-1]["_probs"], seeds[-1]["_y"], seeds[-1]["_un"] = pr, y, un
                ens_probs = np.mean([s["_probs"] for s in seeds], 0)
                y, un = seeds[0]["_y"], seeds[0]["_un"]
                ens = metricas(y, ens_probs, un, classes)
                ens["auc_macro"] = float(np.nanmean([ens[f"auc_{c}"] for c in classes]))
                ic = bootstrap(y, ens_probs, un, classes, rng)
                por_teste[conjunto] = (seeds, ens, ic)
            for k in chaves:
                cel = []
                for conjunto in ("teste_interno", "teste"):
                    seeds, ens, _ = por_teste[conjunto]
                    v = np.array([s[k] for s in seeds])
                    cel.append(f"{v.mean():.3f} ± {v.std(ddof=1) if len(v) > 1 else 0:.3f}".rjust(22) + f"{ens[k]:>8.3f}")
                queda = por_teste["teste_interno"][1][k] - por_teste["teste"][1][k]
                texto.append(f"    {k:<24}" + "".join(cel) + f"{queda:>+13.3f}")
            for k in ("auc_macro", "f1_macro"):
                partes = []
                for conjunto in ("teste_interno", "teste"):
                    _, ens, ic = por_teste[conjunto]
                    partes.append(f"{conjunto} {ens[k]:.3f} [{ic[k][0]:.3f}-{ic[k][1]:.3f}]")
                texto.append(f"    ens {k:<20}" + " · ".join(partes))
            resumo[(fase, tipo)] = por_teste
            texto.append("")
    viz = PASTA / "vizinhanca.txt"
    if viz.exists():
        texto += ["=== vizinhança (de vizinhanca.txt)", *("  " + l for l in viz.read_text(encoding="utf-8").splitlines()[8:])]
    (PASTA / "comparacao.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    print("\n".join(texto))
    figura(resumo)


def base_pastas(tipo, fase):
    return [p for p in sorted((PASTA / tipo).glob(f"{fase}_seed*")) if (p / "metricas.json").exists()]


def ler_auc_val(pasta):
    return json.loads((pasta / "metricas.json").read_text(encoding="utf-8"))["validacao"]["auc_macro"]


def figura(resumo):
    sims = np.load(PASTA / "vizinhanca_sim.npz") if (PASTA / "vizinhanca_sim.npz").exists() else None
    cores = {"agrupado": "#257de0", "aleatorio": "#f47230"}  # slots 1 e 2 da paleta categórica validada
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    for linha, fase in zip(axes, config.FASES):
        classes = config.CLASSES_POR_FASE[fase]
        for ax, k, titulo in ((linha[0], "auc_macro", "AUC macro"), (linha[1], "f1_macro", "F1 macro")):
            for j, tipo in enumerate(TIPOS):
                if (fase, tipo) not in resumo:
                    continue
                for xi, conjunto in enumerate(("teste_interno", "teste")):
                    seeds, ens, ic = resumo[(fase, tipo)][conjunto]
                    vals = [np.nanmean([s[f"auc_{c}"] for c in classes]) if k == "auc_macro" else s[k] for s in seeds]
                    x = xi + (j - 0.5) * 0.36
                    ax.bar(x, ens[k], width=0.34, color=cores[tipo], alpha=0.85,
                           label=tipo if xi == 0 else None)
                    ax.errorbar(x, ens[k], yerr=[[ens[k] - ic[k][0]], [ic[k][1] - ens[k]]], color="#0b0b0b", lw=1,
                                capsize=3)
                    ax.scatter([x] * len(vals), vals, s=14, color="white", edgecolor="#0b0b0b", zorder=3, lw=0.8)
                    ax.text(x, min(ic[k][1], 1.0) + 0.015, f"{ens[k]:.2f}", ha="center", va="bottom", fontsize=8,
                            color="#0b0b0b")
            ax.set_xticks([0, 1], ["teste interno\n(10% do pool)", "data/test\n(17 pacientes)"], fontsize=8)
            ax.set_ylim(0, 1.12)
            ax.set_title(f"{fase} · {titulo} (ensemble, IC 95%; pontos = seeds)", loc="left", fontsize=9)
            ax.grid(axis="y", color="#e4e3df", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(fontsize=8, frameon=False, loc="lower right")
        ax = linha[2]
        if sims is not None:
            bins = np.linspace(0.8, 1.0, 41)
            for tipo in TIPOS:
                ax.hist(sims[f"{fase}_{tipo}_interno"], bins=bins, histtype="step", lw=2, color=cores[tipo],
                        density=True, label=f"teste interno · {tipo}")
            ax.hist(sims[f"{fase}_agrupado_datatest"], bins=bins, histtype="step", lw=1.5, ls="--", color="#0b0b0b",
                    density=True, label="data/test")
            ax.set_title(f"{fase} · similaridade com o treino mais parecido\n(cosseno, features ImageNet)", loc="left",
                         fontsize=9)
            ax.legend(fontsize=7, frameon=False, loc="upper left")
            ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(PASTA / "comparacao.png", dpi=130, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("splits")
    t = sub.add_parser("treinar")
    t.add_argument("--fila", required=True, choices=config.FASES)
    t.add_argument("--tipos", nargs="+", default=list(TIPOS), choices=TIPOS)
    t.add_argument("--threads", type=int, default=3)
    sub.add_parser("vizinhanca")
    sub.add_parser("comparar")
    a = p.parse_args()
    {"splits": cmd_splits, "treinar": cmd_treinar, "vizinhanca": cmd_vizinhanca, "comparar": cmd_comparar}[a.cmd](a)


if __name__ == "__main__":
    main()
