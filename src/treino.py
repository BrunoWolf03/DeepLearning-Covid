"""Loop de treino com transfer learning em duas etapas e early stopping."""

import copy
import time

import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from src import config
from src.avaliacao import metricas_slice
from src.modelos import congelar_backbone, parametros_treinaveis


def rodar_epoca(modelo, loader, criterio, otimizador, device=config.DEVICE):
    """Uma época de treino. Retorna (loss média, acurácia)."""
    soma_loss, acertos, n = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        otimizador.zero_grad()
        saida = modelo(x)
        loss = criterio(saida, y)
        loss.backward()
        otimizador.step()
        soma_loss += loss.item() * len(y)
        acertos += (saida.argmax(1) == y).sum().item()
        n += len(y)
    return soma_loss / n, acertos / n


@torch.no_grad()
def avaliar_validacao(modelo, loader, criterio, device=config.DEVICE):
    """Uma passada só: retorna (loss média, probabilidades, rótulos)."""
    modelo.eval()
    soma, probs, rotulos = 0.0, [], []
    for x, y in loader:
        saida = modelo(x.to(device))
        soma += criterio(saida, y.to(device)).item() * len(y)
        probs.append(torch.softmax(saida, dim=1).cpu())
        rotulos.append(y)
    y = torch.cat(rotulos).numpy()
    return soma / len(y), torch.cat(probs).numpy(), y


def treinar(modelo, loaders, classes, epocas_cabeca=3, epocas_ft=30, lr_cabeca=1e-3, lr_ft=1e-4,
            weight_decay=1e-4, paciencia=6, criterio=None, n_livres=0, bn_congelado=False, device=config.DEVICE, log=print):
    """Etapa 1: só a cabeça (backbone congelado). Etapa 2: fine-tuning da rede toda
    (ou só dos n_livres últimos blocos, se n_livres > 0).

    A melhor época (entre todas) é a de maior AUC macro na validação; o early
    stopping só interrompe a etapa 2. Retorna o modelo com os pesos da melhor época,
    o histórico e o número da melhor época.
    """
    modelo.to(device)
    criterio = criterio or nn.CrossEntropyLoss()
    historico = []
    melhor = {"auc": -1.0, "epoca": 0, "pesos": None}
    epoca = 0

    for etapa, n_epocas, lr in (("cabeça", epocas_cabeca, lr_cabeca), ("fine-tuning", epocas_ft, lr_ft)):
        if n_epocas == 0:
            continue
        congelar = etapa == "cabeça"
        congelar_backbone(modelo, congelar, n_livres, bn_congelado)
        otimizador = torch.optim.AdamW(parametros_treinaveis(modelo), lr=lr, weight_decay=weight_decay)
        sem_melhora = 0
        for _ in range(n_epocas):
            epoca += 1
            inicio = time.time()
            modelo.train()
            congelar_backbone(modelo, congelar, n_livres, bn_congelado)  # model.train() reativa o BatchNorm; recongela
            loss_t, acc_t = rodar_epoca(modelo, loaders["treino"], criterio, otimizador, device)
            loss_v, probs_v, y_v = avaliar_validacao(modelo, loaders["validacao"], criterio, device)
            m = metricas_slice(y_v, probs_v.argmax(1), classes)
            auc = auc_macro(y_v, probs_v, len(classes))
            historico.append({"epoca": epoca, "etapa": etapa, "loss_treino": loss_t, "acc_treino": acc_t,
                              "loss_val": loss_v, "acc_val": m["acuracia"], "f1_val": m["f1_macro"],
                              "auc_val": auc, "segundos": time.time() - inicio})
            # Seleção pela AUC macro (não depende do limiar 0,5, que trava o F1 quando o
            # modelo prevê só a classe majoritária). Vale para todas as épocas.
            marca = ""
            if auc > melhor["auc"]:
                melhor = {"auc": auc, "epoca": epoca, "pesos": copy.deepcopy(modelo.state_dict())}
                sem_melhora = 0
                marca = " *"
            else:
                sem_melhora += 1
            log(f"época {epoca:>3} [{etapa}] loss {loss_t:.4f}/{loss_v:.4f} · acc treino {acc_t:.3f} · "
                f"val acc {m['acuracia']:.3f} F1 {m['f1_macro']:.3f} AUC {auc:.3f} · "
                f"{time.time() - inicio:.0f}s{marca}")
            if etapa == "fine-tuning" and sem_melhora >= paciencia:
                log(f"early stopping: {paciencia} épocas sem melhora na AUC da validação")
                break

    modelo.load_state_dict(melhor["pesos"])
    log(f"melhor época: {melhor['epoca']} (AUC macro validação {melhor['auc']:.3f})")
    return modelo, historico, melhor["epoca"]


def auc_macro(y, probs, n_classes):
    """AUC one-vs-rest média entre as classes (binário: AUC da classe 1)."""
    if n_classes == 2:
        return float(roc_auc_score(y, probs[:, 1]))
    return float(roc_auc_score(y, probs, multi_class="ovr", average="macro", labels=list(range(n_classes))))


class FocalLoss(nn.Module):
    """Focal loss (Lin et al., 2017): CE * (1 - p_correta)^gamma, com pesos de classe opcionais."""

    def __init__(self, gamma=2.0, pesos=None):
        super().__init__()
        self.gamma = gamma
        self.register_buffer("pesos", pesos if pesos is not None else None)

    def forward(self, logits, y):
        logp = torch.log_softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)
        perda = -((1 - logp.exp()) ** self.gamma) * logp
        if self.pesos is not None:
            w = self.pesos.to(logits.device)[y]
            return (perda * w).sum() / w.sum()
        return perda.mean()


def pesos_inverso_frequencia(rotulos, n_classes):
    """Pesos ~ 1 / frequência, normalizados para média 1 por amostra."""
    contagem = torch.bincount(torch.as_tensor(rotulos), minlength=n_classes).float()
    pesos = contagem.sum() / (n_classes * contagem.clamp(min=1))
    return pesos
