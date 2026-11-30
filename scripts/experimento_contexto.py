"""Experimento B: entrada 2,5D (canais = slices z-1, z, z+1) na MobileNetV2 pré-treinada (29/11/2026).

Receita da linha de base, 3 seeds. Vizinhos e alinhamento: src/dados.py (SliceDataset,
mapa_vizinhos). Braços (pastas em results/):
    contexto25d/<fase>_seed<N>           --contexto 1 (as duas fases)
    contexto25d/recorte/expiracao_seed<N> --contexto 1 --preproc recorte (melhor achado da expiração, D12)
    contexto25d/d11/parenquima_seed<N>   --contexto 1 --dist-vizinho 11 (controle do atalho "sem vizinho"
                                         no parênquima: os normal+outros do treino são esparsos no z)
    contexto25d/repro_linha_base/expiracao_seed42  linha de base de novo, com o código novo (reprodutibilidade)

    python -m scripts.experimento_contexto treinar --fila expiracao
    python -m scripts.experimento_contexto treinar --fila parenquima [--bracos contexto25d/d11]
    python -m scripts.experimento_contexto vizinhos
    python -m scripts.experimento_contexto comparar

Saída em results/contexto25d/: vizinhos.txt, comparacao.txt/.png, auc_com_pulmao.txt,
avaliacao/ e avaliacao_recorte_d11/ (avaliacao_final.py: tabela com IC, Grad-CAM).
"""

import argparse
import json
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from scripts import rodar_etapas_4_5 as base
from scripts.agregar_exames import scores_paciente
from scripts.avaliacao_final import bootstrap, metricas
from src import config
from src.agregacao import carregar, ensemble, limiar_f1, rotulos_exame
from src.dados import carregar_indice, filtrar, mapa_vizinhos

PASTA = config.RESULTS_DIR / "contexto25d"
BRACOS = {
    "expiracao": {"contexto25d/repro_linha_base": ([], [42]),
                  "contexto25d": (["--contexto", "1"], base.SEEDS),
                  "contexto25d/recorte": (["--contexto", "1", "--preproc", "recorte"], base.SEEDS)},
    "parenquima": {"contexto25d": (["--contexto", "1"], base.SEEDS),
                   "contexto25d/d11": (["--contexto", "1", "--dist-vizinho", "11"], base.SEEDS)},
}
COMPARAR = {
    "parenquima": ["linha_base", "contexto25d", "contexto25d/d11"],
    "expiracao": ["linha_base", "contexto25d", "pulmao_recorte", "contexto25d/recorte"],
}
# (referência, 2,5D) decididos pela validação
PARES = {"parenquima": [("linha_base", "contexto25d")],
         "expiracao": [("linha_base", "contexto25d"), ("pulmao_recorte", "contexto25d/recorte")]}
CORES = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # paleta categórica validada, ordem fixa


def cmd_treinar(a):
    base.PASTA = PASTA
    PASTA.mkdir(parents=True, exist_ok=True)
    bracos = a.bracos or list(BRACOS[a.fila])
    fila = a.fila + ("_" + "_".join(b.split("/")[-1] for b in a.bracos) if a.bracos else "")
    base.log(fila, "=== início ===")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for nome in bracos:
        args, seeds = BRACOS[a.fila][nome]
        for seed in seeds:
            base.treinar(fila, nome, a.fila, seed, args, a.threads)
    base.log(fila, "=== fila concluída ===")


# ------------------------------------------------------------------ vizinhos

def cmd_vizinhos(_a):
    """% de slices sem vizinho por fase x conjunto x classe, |dz| usado e saltos do teste."""
    R = carregar_indice()
    txt = ["VIZINHOS DO 2,5D (k = 1) · vizinho = slice existente da mesma fase e do mesmo paciente/bloco",
           "sem ant./post. = nenhum slice a |dz| <= dist_max naquela direção: o canal recebe o slice central",
           "nenhum = os 3 canais iguais (= entrada da linha de base) · outra cl. = algum vizinho com outro rótulo",
           "|dz|=1 e |dz| méd.: entre os vizinhos encontrados", ""]
    for dm in (3, 11):
        txt.append(f"--- dist_max {dm} (|dz| <= {dm})")
        txt.append(f"{'fase':<11}{'conjunto':<10}{'classe':<15}{'n':>6}{'sem ant.':>10}{'sem post.':>10}{'nenhum':>8}"
                   f"{'outra cl.':>10}{'|dz|=1':>8}{'|dz| méd.':>10}")
        for fase in config.FASES:
            for conj in ("treino", "validacao", "teste"):
                regs = filtrar(R, fase=fase, conjunto=conj)
                viz, dist = mapa_vizinhos(regs, 1, dm)
                for c in config.CLASSES_POR_FASE[fase]:
                    idx = [i for i, r in enumerate(regs) if r.classe == c]
                    d = np.array([x for i in idx for x in dist[i] if x])
                    ant = np.mean([viz[i][0] is None for i in idx])
                    pos = np.mean([viz[i][1] is None for i in idx])
                    nen = np.mean([viz[i] == (None, None) for i in idx])
                    out = np.mean([any(j is not None and regs[j].classe != c for j in viz[i]) for i in idx])
                    txt.append(f"{fase:<11}{conj:<10}{c:<15}{len(idx):>6}{ant:>10.1%}{pos:>10.1%}{nen:>8.1%}"
                               f"{out:>10.1%}{(d == 1).mean() if len(d) else np.nan:>8.1%}"
                               f"{d.mean() if len(d) else np.nan:>10.2f}")
        txt.append("")
    txt.append("TESTE: pacientes com > 2 slices sem algum vizinho (dist_max 3; 2 = as pontas de uma série contínua).")
    txt.append("Saltos conhecidos no contador: 2183008, 2173228, 2171029 (expiração). Tratados igual ao treino.")
    for fase in config.FASES:
        regs = filtrar(R, fase=fase, conjunto="teste")
        viz, _ = mapa_vizinhos(regs, 1, 3)
        for pac in sorted({r.paciente for r in regs}):
            idx = [i for i, r in enumerate(regs) if r.paciente == pac]
            sem = [i for i in idx if None in viz[i]]
            if len(sem) > 2:
                classes, n = np.unique([regs[i].classe for i in sem], return_counts=True)
                txt.append(f"  {fase:<11}{pac}  {len(sem):>3} de {len(idx):>4} sem algum vizinho ("
                           + ", ".join(f"{c} {k}" for c, k in zip(classes, n)) + ")")
    (PASTA / "vizinhos.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))


# ------------------------------------------------------------------ comparação

def auc_val_seeds(nome, fase):
    return [json.loads((p / "metricas.json").read_text(encoding="utf-8"))["validacao"]["auc_macro"]
            for p in sorted((config.RESULTS_DIR / nome).glob(f"{fase}_seed*")) if (p / "metricas.json").exists()]


def auc_exame(teste, limiar):
    """AUC por exame (scores top5 e máximo) de cada padrão."""
    sc = scores_paciente(teste, limiar)
    reais = rotulos_exame(teste)
    pacs = sorted(sc)
    out = {}
    for c in [c for c in teste.classes if c != config.NORMAL]:
        y = np.array([reais[p][f"tem_{c}"] for p in pacs])
        for s in ("top5", "max"):
            out[f"exame_{s}_{c}"] = float(roc_auc_score(y, [sc[p][c][s] for p in pacs]))
    return out


def atalho_vizinho(pred, fase, conjunto):
    """AUC macro em todos os slices x só nos que têm os DOIS vizinhos (|dz| <= 3), e a fração destes."""
    regs = filtrar(carregar_indice(), fase=fase, conjunto=conjunto)
    viz, _ = mapa_vizinhos(regs, 1, 3)
    completo = {r.uid: None not in v for r, v in zip(regs, viz)}
    m = np.array([completo[u] for u in pred.uid])

    def auc(sel):
        return float(np.mean([roc_auc_score(pred.y[sel] == i, pred.probs[sel, i]) for i in range(len(pred.classes))
                              if 0 < (pred.y[sel] == i).sum() < sel.sum()]))
    return auc(np.ones(len(m), bool)), auc(m), float(m.mean())


def cmd_comparar(_a):
    rng = np.random.default_rng(0)
    txt = ["COMPARAÇÃO · 2,5D (canais z-1, z, z+1) x linha de base · receita da linha de base, 3 seeds",
           "teste = 17 pacientes · ens = ensemble das seeds [IC 95% bootstrap de pacientes] · seeds = média ± dp",
           "f1_macro_lim / f1_rara_lim: limiar de vias aéreas escolhido na VALIDAÇÃO (F1 máx.)",
           "exame_*: AUC por exame do score top5 / máximo (17 exames; 16 na expiração)",
           "validação 'só com os 2 vizinhos': exclui os slices em que algum canal é o central replicado (atalho)", ""]
    dados = {}
    for fase in config.FASES:
        txt.append(f"=== {fase}")
        dados[fase] = {}
        for nome in COMPARAR[fase]:
            val, teste = carregar(nome, fase, "validacao"), carregar(nome, fase, "teste")
            if not teste:
                txt.append(f"  {nome}: sem resultados")
                continue
            binario = len(teste[0].classes) == 2
            ev, et = ensemble(val), ensemble(teste)
            lim = limiar_f1(ev.y == 1, ev.probs[:, 1]) if binario else None
            m = {**metricas(et, lim), **auc_exame(et, lim)}
            ic = bootstrap(et, lim, rng)
            por_seed = []
            for v, t in zip(val, teste):
                ls = limiar_f1(v.y == 1, v.probs[:, 1]) if binario else None
                por_seed.append({**metricas(t, ls), **auc_exame(t, ls)})
            av = auc_val_seeds(nome, fase)
            a_todos, a_viz, frac = atalho_vizinho(ev, fase, "validacao")
            txt.append(f"  {nome} ({len(teste)} seeds) · AUC macro validação {np.mean(av):.3f} ± "
                       f"{np.std(av, ddof=1) if len(av) > 1 else 0:.3f} · ensemble na validação: todos {a_todos:.3f}"
                       f" / só com os 2 vizinhos ({frac:.0%} dos slices) {a_viz:.3f}")
            for k in m:
                s = np.array([x[k] for x in por_seed])
                faixa = f" [{ic[k][0]:.3f}-{ic[k][1]:.3f}]" if k in ic else " " * 14
                txt.append(f"    {k:<26}{m[k]:.3f}{faixa}   seeds {s.mean():.3f} ± "
                           f"{s.std(ddof=1) if len(s) > 1 else 0:.3f}")
            dados[fase][nome] = {"auc_val": av, "ens": m, "seeds": por_seed}
        txt.append("  escolha pela VALIDAÇÃO (AUC macro média das seeds; regra do projeto):")
        for ref, novo in PARES[fase]:
            if ref not in dados[fase] or novo not in dados[fase]:
                continue
            v_ref, v_novo = np.mean(dados[fase][ref]["auc_val"]), np.mean(dados[fase][novo]["auc_val"])
            chaves = [k for k in dados[fase][ref]["ens"] if k.startswith("auc_")]
            t_ref = np.mean([dados[fase][ref]["ens"][k] for k in chaves])
            t_novo = np.mean([dados[fase][novo]["ens"][k] for k in chaves])
            concorda = (t_novo > t_ref) == (v_novo > v_ref)
            txt.append(f"    {ref} {v_ref:.3f} x {novo} {v_novo:.3f} -> escolhido {novo if v_novo > v_ref else ref}"
                       f" · teste (AUC média dos padrões, ensemble) {ref} {t_ref:.3f} x {novo} {t_novo:.3f} -> "
                       f"o teste {'CONCORDA' if concorda else 'DISCORDA'} da validação")
        txt.append("")
    (PASTA / "comparacao.txt").write_text("\n".join(txt) + "\n", encoding="utf-8")
    print("\n".join(txt))
    plot(dados)
    # AUC só em slices com pulmão (scripts/auc_com_pulmao.py) e Grad-CAM (scripts/avaliacao_final.py)
    py = [sys.executable, "-m"]
    subprocess.run(py + ["scripts.auc_com_pulmao", "--saida", "contexto25d", "--bracos", "linha_base", "contexto25d",
                         "contexto25d/d11", "pulmao_recorte", "contexto25d/recorte"], cwd=config.ROOT, check=True)
    subprocess.run(py + ["scripts.avaliacao_final", "--parenquima", "contexto25d", "--expiracao", "contexto25d",
                         "--comparar-parenquima", "linha_base", "--comparar-expiracao", "linha_base",
                         "--saida", "contexto25d/avaliacao"], cwd=config.ROOT, check=True)
    subprocess.run(py + ["scripts.avaliacao_final", "--parenquima", "contexto25d/d11", "--expiracao",
                         "contexto25d/recorte", "--comparar-expiracao", "pulmao_recorte",
                         "--saida", "contexto25d/avaliacao_recorte_d11"], cwd=config.ROOT, check=True)


def plot(dados):
    paineis = {"parenquima": [("auc_val", "AUC macro validação"), ("auc_fibrose", "AUC fibrose (teste)"),
                              ("auc_reabsorção", "AUC reabsorção (teste)"),
                              ("exame_top5_reabsorção", "AUC exame reabsorção (top5)")],
               "expiracao": [("auc_val", "AUC macro validação"), ("auc_vias aéreas", "AUC vias aéreas (teste)"),
                             ("auprc_vias aéreas", "AUPRC vias aéreas (teste)"),
                             ("exame_top5_vias aéreas", "AUC exame vias aéreas (top5)")]}
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for linha, fase in zip(axes, config.FASES):
        nomes = COMPARAR[fase]
        for ax, (k, titulo) in zip(linha, paineis[fase]):
            for i, nome in enumerate(nomes):
                if nome not in dados[fase]:
                    continue
                d = dados[fase][nome]
                v = np.array(d["auc_val"] if k == "auc_val" else [s[k] for s in d["seeds"]])
                jit = np.linspace(-0.1, 0.1, len(v)) if len(v) > 1 else [0]
                ax.scatter(i + np.asarray(jit), v, s=40, color=CORES[i], edgecolor="white", lw=2, zorder=3)
                ax.hlines(v.mean(), i - 0.25, i + 0.25, color="#0b0b0b", lw=2, zorder=4)
                if k != "auc_val":
                    ax.scatter([i + 0.32], [d["ens"][k]], marker="D", s=30, color="#0b0b0b", zorder=4)
                ax.text(i, 1.01, f"{v.mean():.3f}", ha="center", va="bottom", fontsize=8, color="#0b0b0b",
                        transform=ax.get_xaxis_transform())
            ax.set_xticks(range(len(nomes)), [n.replace("contexto25d", "2,5D").replace("pulmao_", "") for n in nomes],
                          fontsize=8, rotation=20)
            ax.set_title(f"{fase} · {titulo}", loc="left", fontsize=9, pad=16)
            ax.grid(axis="y", color="#e4e3df", lw=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(axis="y", labelsize=8)
            ax.set_xlim(-0.5, len(nomes) - 0.3)
            ax.margins(y=0.08)
    fig.suptitle("2,5D x linha de base · pontos = seeds, traço = média das seeds, losango = ensemble",
                 fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(PASTA / "comparacao.png", dpi=130, facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("treinar")
    t.add_argument("--fila", required=True, choices=config.FASES)
    t.add_argument("--bracos", nargs="*", default=None)
    t.add_argument("--threads", type=int, default=3)
    sub.add_parser("vizinhos")
    sub.add_parser("comparar")
    a = p.parse_args()
    {"treinar": cmd_treinar, "vizinhos": cmd_vizinhos, "comparar": cmd_comparar}[a.cmd](a)


if __name__ == "__main__":
    main()
