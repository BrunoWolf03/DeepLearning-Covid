"""Etapa 8: avaliação final, IC por bootstrap de pacientes, Grad-CAM e análise de erros.

    python -m scripts.avaliacao_final --parenquima <nome> --expiracao <nome> \
        --comparar-parenquima linha_base etapa4/cabeca10 ... --comparar-expiracao linha_base etapa5/pesos ...

1. Tabela de slices (TESTE) por configuração: ensemble das seeds, AUC e AUPRC por
   padrão, F1 macro (argmax e, na expiração, limiar da validação), média ± dp entre
   seeds, IC 95% por bootstrap de PACIENTES (o paciente é a unidade independente).
2. Modelo final: matriz de confusão de slices, métricas por paciente.
3. Atalho de anatomia: erro em slices COM e SEM pulmão (results/intensidade).
4. Erros por posição no exame (bordas x meio do eixo z).
5. Grad-CAM (seed 42 do modelo final): acertos e erros mais confiantes de cada classe.

Saída: results/final/avaliacao_final.txt, matriz_confusao_<fase>.png, gradcam_<fase>.png
"""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src import config
from src.agregacao import carregar, ensemble, limiar_f1
from src.avaliacao import plot_matriz_confusao
from src.dados import SliceDataset, carregar_caixas, carregar_indice, filtrar, transform_avaliacao
from src.modelos import criar_mobilenetv2

SAIDA = config.RESULTS_DIR / "final"
N_BOOT = 1000


def metricas(pred, limiar=None):
    """AUC/AUPRC por padrão e F1 macro de um conjunto de predições."""
    d = {}
    for i, c in enumerate(pred.classes):
        if c == config.NORMAL:
            continue
        y = pred.y == i
        d[f"auc_{c}"] = roc_auc_score(y, pred.probs[:, i])
        d[f"auprc_{c}"] = average_precision_score(y, pred.probs[:, i])
    d["f1_macro"] = f1_score(pred.y, pred.probs.argmax(1), average="macro", zero_division=0)
    if limiar is not None:
        d["f1_macro_lim"] = f1_score(pred.y, (pred.probs[:, 1] >= limiar).astype(int), average="macro",
                                     zero_division=0)
        d["f1_rara_lim"] = f1_score(pred.y, (pred.probs[:, 1] >= limiar).astype(int), zero_division=0)
    return d


def bootstrap(pred, limiar, rng):
    pacs = np.unique(pred.paciente)
    idx = {p: np.flatnonzero(pred.paciente == p) for p in pacs}
    amostras = []
    for _ in range(N_BOOT):
        sel = np.concatenate([idx[p] for p in rng.choice(pacs, len(pacs))])
        sub = pred.subconjunto(sel)
        if all(0 < (sub.y == i).sum() < len(sub.y) for i in range(len(pred.classes))):
            amostras.append(metricas(sub, limiar))
    return {k: (np.percentile([a[k] for a in amostras], 2.5), np.percentile([a[k] for a in amostras], 97.5))
            for k in amostras[0]}


def tabela(fase, nomes, rng):
    linhas = [f"== {fase}: slices do TESTE · ensemble das seeds [IC 95% bootstrap de pacientes] · seeds média±dp"]
    resultados = {}
    for nome in nomes:
        val, teste = carregar(nome, fase, "validacao"), carregar(nome, fase, "teste")
        if not teste:
            continue
        binario = len(teste[0].classes) == 2
        ens_v, ens_t = ensemble(val), ensemble(teste)
        lim = limiar_f1(ens_v.y == 1, ens_v.probs[:, 1]) if binario else None
        m = metricas(ens_t, lim)
        ic = bootstrap(ens_t, lim, rng)
        por_seed = [metricas(t, limiar_f1(v.y == 1, v.probs[:, 1]) if binario else None) for v, t in zip(val, teste)]
        resultados[nome] = m
        linhas.append(f"  {nome} ({len(teste)} seeds)")
        for k in m:
            s = np.array([x[k] for x in por_seed])
            linhas.append(f"    {k:<22}{m[k]:.3f} [{ic[k][0]:.3f}-{ic[k][1]:.3f}]   seeds {s.mean():.3f}±"
                          f"{s.std(ddof=1) if len(s) > 1 else 0:.3f}")
    return linhas, resultados


def anatomia_e_posicao(pred, limiar):
    """Taxa de erro em slices com/sem pulmão e por posição no eixo z."""
    with open(config.RESULTS_DIR / "intensidade" / "intensidade_slices.csv", encoding="utf-8") as f:
        pulmao = {l["uid"]: float(l["frac_pulmao"]) for l in csv.DictReader(f)}
    fp = np.array([pulmao[u] for u in pred.uid])
    yhat = (pred.probs[:, 1] >= limiar).astype(int) if limiar is not None else pred.probs.argmax(1)
    erro = yhat != pred.y
    normal = pred.y == 0
    linhas = ["  atalho de anatomia (slices REAIS normal+outros; FP = predito como doença):"]
    for nome, m in (("sem pulmão (<1%)", fp < 0.01), ("com pulmão (>=1%)", fp >= 0.01)):
        sel = normal & m
        linhas.append(f"    {nome:<20} n {sel.sum():>5} · FP {erro[sel].mean():.1%} · "
                      f"p(doença) média {1 - pred.probs[sel, 0].mean():.3f}")
    com = fp >= 0.01
    for i, c in enumerate(pred.classes):
        if c == config.NORMAL:
            continue
        y = pred.y == i
        linhas.append(f"    AUC {c}: todos os slices {roc_auc_score(y, pred.probs[:, i]):.3f} · só slices COM pulmão "
                      f"{roc_auc_score(y[com], pred.probs[com, i]):.3f} (a diferença é o ganho do atalho anatômico)")
    linhas.append("  erro por posição no exame (ordem_z relativa; terços):")
    pos = np.zeros(len(pred.y))
    for p in np.unique(pred.paciente):
        m = pred.paciente == p
        pos[m] = pred.ordem_z[m] / max(pred.ordem_z[m].max(), 1)
    for nome, m in (("terço superior", pos < 1 / 3), ("terço médio", (pos >= 1 / 3) & (pos < 2 / 3)),
                    ("terço inferior", pos >= 2 / 3)):
        doente = m & ~normal
        linhas.append(f"    {nome:<15} n {m.sum():>5} · erro {erro[m].mean():.1%} · doentes {doente.sum():>4} "
                      f"(erro nelas {erro[doente].mean() if doente.any() else float('nan'):.1%})")
    return linhas, yhat


def por_paciente(pred, yhat):
    linhas = ["  por paciente: % slices corretos · por padrão real -> predito (sens)"]
    for p in np.unique(pred.paciente):
        m = pred.paciente == p
        partes = []
        for i, c in enumerate(pred.classes):
            if c == config.NORMAL:
                continue
            n = (pred.y[m] == i).sum()
            partes.append(f"{c} {n}->{(yhat[m] == i).sum()}" + (f" ({(yhat[m][pred.y[m] == i] == i).mean():.0%})" if n else ""))
        linhas.append(f"    {p}  {(yhat[m] == pred.y[m]).mean():6.1%}  (n={m.sum():>4})  " + " · ".join(partes))
    return linhas


# ------------------------------------------------------------------ Grad-CAM

class GradCAM:
    def __init__(self, modelo):
        self.modelo = modelo.eval()
        self.ativ = None
        modelo.features[-1].register_forward_hook(self._guardar)

    def _guardar(self, _m, _i, saida):
        self.ativ = saida
        saida.register_hook(lambda g: setattr(self, "grad", g))

    def __call__(self, x, classe):
        self.modelo.zero_grad()
        logits = self.modelo(x)
        logits[0, classe].backward()
        pesos = self.grad.mean((2, 3), keepdim=True)
        cam = torch.relu((pesos * self.ativ).sum(1))[0].detach()
        cam = torch.nn.functional.interpolate(cam[None, None], size=x.shape[-2:], mode="bilinear")[0, 0]
        return (cam / (cam.max() + 1e-8)).numpy(), torch.softmax(logits, 1)[0, classe].item()


def gradcam_figura(fase, nome, seed, pred, yhat, caminhos, saida_png, por_tipo=3):
    pasta = config.RESULTS_DIR / nome / f"{fase}_seed{seed}"
    if not (pasta / "modelo.pt").exists():
        return f"  Grad-CAM: sem {pasta / 'modelo.pt'}"
    cfg = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    preproc, contexto = cfg.get("preproc", "nenhum"), cfg.get("contexto", 0)
    entrada = None
    if contexto:
        # 2,5D: a entrada da rede vem do SliceDataset (canais z-k, z, z+k), igual ao treino
        from scripts.treinar_linha_base import CAIXAS_RECORTE
        caixas = carregar_caixas(CAIXAS_RECORTE) if preproc != "nenhum" else None
        ds = SliceDataset(filtrar(carregar_indice(), conjunto="teste"), fase, transform_avaliacao(tres_canais=True),
                          contexto=contexto, dist_max=cfg.get("dist_vizinho", 3), caixas=caixas)
        pos = {r.uid: i for i, r in enumerate(ds.registros)}
        entrada = lambda uid: ds[pos[uid]][0]
    if preproc != "nenhum":
        caminhos = {u: f"data/preproc/{preproc}/{u}.png" for u in caminhos}
    modelo = criar_mobilenetv2(len(pred.classes), pretreinado=False)
    modelo.load_state_dict(torch.load(pasta / "modelo.pt", map_location="cpu", weights_only=True))
    gc = GradCAM(modelo)
    tf = transform_avaliacao()
    casos = []  # (rótulo da linha, índices)
    for i, c in enumerate(pred.classes):
        acerto = np.flatnonzero((pred.y == i) & (yhat == i))
        erro_fn = np.flatnonzero((pred.y == i) & (yhat != i))
        erro_fp = np.flatnonzero((pred.y != i) & (yhat == i))
        ordem = lambda idx: idx[np.argsort(-pred.probs[idx, i])][:por_tipo]
        casos += [(f"{c}: acerto", ordem(acerto), i), (f"{c}: real, não detectado", erro_fn[np.argsort(pred.probs[erro_fn, i])][:por_tipo], i),
                  (f"{c}: falso positivo", ordem(erro_fp), i)]
    casos = [c for c in casos if len(c[1])]
    fig, axes = plt.subplots(len(casos), por_tipo, figsize=(2.3 * por_tipo, 2.4 * len(casos)))
    axes = np.atleast_2d(axes)
    for linha, (rotulo, idx, classe) in zip(axes, casos):
        for ax in linha:
            ax.axis("off")
        for ax, j in zip(linha, idx):
            img = Image.open(config.ROOT / caminhos[pred.uid[j]]).convert("L")
            x = (entrada(pred.uid[j]) if entrada else tf(img))[None].requires_grad_(False)
            cam, p = gc(x, classe)
            ax.imshow(np.asarray(img.resize((224, 224))), cmap="gray")
            ax.imshow(cam, cmap="jet", alpha=0.35)
            ax.set_title(f"{rotulo}\n{pred.paciente[j]} z{pred.ordem_z[j]} · p {pred.probs[j, classe]:.2f}", fontsize=7)
    fig.suptitle(f"Grad-CAM · {fase} · {nome} seed {seed} (mapa da classe indicada)", fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.25 / (2.4 * len(casos))))
    fig.savefig(saida_png, dpi=110, facecolor="white")
    plt.close(fig)
    return f"  Grad-CAM: {saida_png.relative_to(config.ROOT)}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parenquima", required=True)
    p.add_argument("--expiracao", required=True)
    p.add_argument("--comparar-parenquima", nargs="*", default=[])
    p.add_argument("--comparar-expiracao", nargs="*", default=[])
    p.add_argument("--seed-gradcam", type=int, default=42)
    p.add_argument("--saida", default="final", help="pasta em results/")
    a = p.parse_args()
    global SAIDA
    SAIDA = config.RESULTS_DIR / a.saida
    SAIDA.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with open(config.INDICE_CSV, encoding="utf-8") as f:
        caminhos = {l["uid"]: l["caminho"] for l in csv.DictReader(f) if l["conjunto"] == "teste"}

    texto = ["AVALIAÇÃO FINAL (etapa 8) · teste = 17 pacientes, exames completos", ""]
    resumo = {}
    for fase, final, comparar in (("parenquima", a.parenquima, a.comparar_parenquima),
                                  ("expiracao", a.expiracao, a.comparar_expiracao)):
        nomes = list(dict.fromkeys([*comparar, final]))
        linhas, res = tabela(fase, nomes, rng)
        resumo[fase] = {"final": final, "metricas": res}
        texto += linhas + ["", f"== {fase}: modelo final = {final} (ensemble das seeds)"]
        val, teste = ensemble(carregar(final, fase, "validacao")), ensemble(carregar(final, fase, "teste"))
        lim = limiar_f1(val.y == 1, val.probs[:, 1]) if len(teste.classes) == 2 else None
        if lim is not None:
            texto.append(f"  decisão: limiar da validação p(vias aéreas) >= {lim:.3f}")
        lin, yhat = anatomia_e_posicao(teste, lim)
        texto += lin + por_paciente(teste, yhat)
        cm = np.zeros((len(teste.classes),) * 2, dtype=int)
        for yi, pi in zip(teste.y, yhat):
            cm[yi, pi] += 1
        texto.append("  matriz de confusão (linha = real): " + " | ".join(" ".join(map(str, r)) for r in cm))
        plot_matriz_confusao(cm.tolist(), teste.classes, f"{fase} · {final} · teste (slices)",
                             SAIDA / f"matriz_confusao_{fase}.png")
        # Grad-CAM usa a seed escolhida, com a decisão do ensemble
        uma = [t for t in carregar(final, fase, "teste") if t.seeds[0] == a.seed_gradcam]
        if uma:
            u = uma[0]
            o = np.argsort(u.uid)
            u = u.subconjunto(o)
            yhat_u = (u.probs[:, 1] >= lim).astype(int) if lim is not None else u.probs.argmax(1)
            texto.append(gradcam_figura(fase, final, a.seed_gradcam, u, yhat_u, caminhos, SAIDA / f"gradcam_{fase}.png"))
        texto.append("")
    texto.append("Fase x padrão: cada fase tem um modelo próprio (D4), então o modelo não pode usar a fase "
                 "como atalho; a checagem do plano só se aplica a um modelo único.")
    (SAIDA / "avaliacao_final.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    (SAIDA / "avaliacao_final.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2, default=float),
                                                encoding="utf-8")
    print("\n".join(texto))


if __name__ == "__main__":
    main()
