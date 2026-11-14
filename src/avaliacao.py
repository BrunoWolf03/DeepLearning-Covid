"""Predição e métricas por slice e por paciente."""

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from src import config


@torch.no_grad()
def prever(modelo, loader, device=config.DEVICE):
    """Retorna (probabilidades [N, C], rótulos [N]) na ordem do loader."""
    modelo.eval()
    probs, rotulos = [], []
    for x, y in loader:
        probs.append(torch.softmax(modelo(x.to(device)), dim=1).cpu())
        rotulos.append(y)
    return torch.cat(probs).numpy(), torch.cat(rotulos).numpy()


def metricas_slice(y, pred, classes, probs=None):
    """Acurácia, F1 macro e, por classe, sensibilidade, especificidade, precisão e F1.

    Com probs, inclui também a AUC de cada classe (one-vs-rest) e a AUC macro.
    """
    cm = confusion_matrix(y, pred, labels=range(len(classes)))
    total = cm.sum()
    por_classe = {}
    for i, classe in enumerate(classes):
        vp = cm[i, i]
        fn = cm[i].sum() - vp
        fp = cm[:, i].sum() - vp
        vn = total - vp - fn - fp
        por_classe[classe] = {
            "n": int(cm[i].sum()),
            "sensibilidade": _div(vp, vp + fn),
            "especificidade": _div(vn, vn + fp),
            "precisao": _div(vp, vp + fp),
            "f1": _div(2 * vp, 2 * vp + fp + fn),
        }
        if probs is not None:
            alvo = np.asarray(y) == i
            por_classe[classe]["auc"] = (float(roc_auc_score(alvo, probs[:, i]))
                                         if 0 < alvo.sum() < len(alvo) else float("nan"))
    resultado = {
        "acuracia": _div(np.trace(cm), total),
        "f1_macro": float(f1_score(y, pred, labels=range(len(classes)), average="macro", zero_division=0)),
        "por_classe": por_classe,
        "matriz_confusao": cm.tolist(),
    }
    if probs is not None:
        # binário: a AUC das duas classes é a mesma; multiclasse: média OvR
        resultado["auc_macro"] = float(np.nanmean([c["auc"] for c in por_classe.values()]))
    return resultado


def _div(a, b):
    return float(a / b) if b else float("nan")


def metricas_por_paciente(registros, y, pred, classes):
    """Por paciente: % de slices corretos e, por classe, nº real x nº predito de slices."""
    por_paciente = defaultdict(list)
    for r, yi, pi in zip(registros, y, pred):
        por_paciente[r.paciente].append((yi, pi))
    linhas = []
    for paciente in sorted(por_paciente):
        pares = np.array(por_paciente[paciente])
        linha = {"paciente": paciente, "n": len(pares),
                 "pct_corretos": float((pares[:, 0] == pares[:, 1]).mean())}
        for i, classe in enumerate(classes):
            linha[f"real_{classe}"] = int((pares[:, 0] == i).sum())
            linha[f"pred_{classe}"] = int((pares[:, 1] == i).sum())
        linhas.append(linha)
    return linhas


def salvar_predicoes(caminho: Path, registros, probs, classes):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paciente", "grupo", "conjunto", "fase", "ordem_z", "uid", "classe_real",
                    "classe_predita", *(f"p_{c}" for c in classes)])
        for r, p in zip(registros, probs):
            w.writerow([r.paciente, r.grupo, r.conjunto, r.fase, r.ordem_z, r.uid, r.classe,
                        classes[int(p.argmax())], *(f"{v:.5f}" for v in p)])


def salvar_csv(caminho: Path, linhas):
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]))
        w.writeheader()
        w.writerows(linhas)


def texto_metricas(nome, m):
    auc = f" · AUC macro {m['auc_macro']:.3f}" if "auc_macro" in m else ""
    linhas = [f"{nome}: acurácia {m['acuracia']:.3f} · F1 macro {m['f1_macro']:.3f}{auc}",
              f"  {'classe':<16}{'n':>6}{'sens':>8}{'espec':>8}{'prec':>8}{'f1':>8}{'auc':>8}"]
    for classe, c in m["por_classe"].items():
        linhas.append(f"  {classe:<16}{c['n']:>6}{c['sensibilidade']:>8.3f}{c['especificidade']:>8.3f}"
                      f"{c['precisao']:>8.3f}{c['f1']:>8.3f}{c.get('auc', float('nan')):>8.3f}")
    linhas.append("  matriz de confusão (linha = real, coluna = predito):")
    for classe, row in zip(m["por_classe"], m["matriz_confusao"]):
        linhas.append(f"    {classe:<16}" + "".join(f"{v:>7}" for v in row))
    return "\n".join(linhas)


def plot_matriz_confusao(cm, classes, titulo, caminho: Path):
    cm = np.array(cm)
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    fig, ax = plt.subplots(figsize=(1.6 * len(classes) + 1.8, 1.4 * len(classes) + 1.2))
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            cor = "white" if norm[i, j] > 0.6 else "#0b0b0b"
            ax.text(j, i, f"{cm[i, j]}\n{norm[i, j]:.0%}", ha="center", va="center", fontsize=9, color=cor)
    ax.set_xticks(range(len(classes)), classes, fontsize=9)
    ax.set_yticks(range(len(classes)), classes, fontsize=9)
    ax.set_xlabel("predito", fontsize=9)
    ax.set_ylabel("real", fontsize=9)
    ax.set_title(titulo, fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(caminho, dpi=130, facecolor="white")
    plt.close(fig)


def plot_historico(historico, caminho: Path):
    epocas = [h["epoca"] for h in historico]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].plot(epocas, [h["loss_treino"] for h in historico], color="#2a78d6", lw=2, label="treino")
    axes[0].plot(epocas, [h["loss_val"] for h in historico], color="#eb6834", lw=2, label="validação")
    axes[0].set_title("loss", loc="left", fontsize=10)
    axes[1].plot(epocas, [h["f1_val"] for h in historico], color="#eb6834", lw=2, label="F1 macro validação")
    axes[1].plot(epocas, [h["auc_val"] for h in historico], color="#1baf7a", lw=2, label="AUC macro validação")
    axes[1].plot(epocas, [h["acc_treino"] for h in historico], color="#2a78d6", lw=2, label="acurácia treino")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("métricas", loc="left", fontsize=10)
    inicio_ft = next((h["epoca"] for h in historico if h["etapa"] == "fine-tuning"), None)
    for ax in axes:
        if inicio_ft is not None:
            ax.axvline(inicio_ft - 0.5, color="#8f8e89", lw=1, ls="--")
        ax.set_xlabel("época", fontsize=9)
        ax.grid(color="#e4e3df", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(caminho, dpi=120, facecolor="white")
    plt.close(fig)
