"""Modelos de classificação de slices."""

from torch import nn
from torchvision import models


def criar_mobilenetv2(n_classes: int, pretreinado: bool = True, dropout: float = 0.2) -> nn.Module:
    """MobileNetV2 (ImageNet) com a última camada trocada para n_classes saídas."""
    pesos = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretreinado else None
    modelo = models.mobilenet_v2(weights=pesos)
    modelo.classifier[0].p = dropout
    modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, n_classes)
    return modelo


def congelar_backbone(modelo: nn.Module, congelar: bool = True, n_livres: int = 0, bn_congelado: bool = False):
    """Congela (ou libera) o backbone; o classificador fica sempre livre.

    congelar=True: backbone todo congelado. congelar=False: com n_livres = 0 libera
    o backbone todo; com n_livres = k libera só os k últimos blocos de `features`
    (a MobileNetV2 tem 19). Blocos congelados ficam em modo eval, para o BatchNorm
    não atualizar as médias do ImageNet com poucos dados. bn_congelado=True mantém
    TODOS os BatchNorm em modo eval (médias do ImageNet), mesmo nos blocos livres:
    os pesos treinam, mas as estatísticas não mudam.
    """
    blocos = list(modelo.features)
    primeiro_livre = len(blocos) if congelar else (len(blocos) - n_livres if n_livres else 0)
    for i, bloco in enumerate(blocos):
        livre = i >= primeiro_livre
        for p in bloco.parameters():
            p.requires_grad = livre
        bloco.train(livre and modelo.training)
    if bn_congelado:
        for mod in modelo.features.modules():
            if isinstance(mod, nn.BatchNorm2d):
                mod.eval()


def parametros_treinaveis(modelo: nn.Module):
    return [p for p in modelo.parameters() if p.requires_grad]
