"""Modelos de classificação de slices."""

from torch import nn
from torchvision import models


def criar_mobilenetv2(n_classes: int, pretreinado: bool = True) -> nn.Module:
    """MobileNetV2 (ImageNet) com a última camada trocada para n_classes saídas."""
    pesos = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretreinado else None
    modelo = models.mobilenet_v2(weights=pesos)
    modelo.classifier[1] = nn.Linear(modelo.classifier[1].in_features, n_classes)
    return modelo


def congelar_backbone(modelo: nn.Module, congelar: bool = True):
    """Congela (ou libera) tudo menos o classificador.

    As camadas BatchNorm congeladas ficam em modo eval, para não atualizar as
    médias do ImageNet com poucos dados enquanto só a cabeça treina.
    """
    for p in modelo.features.parameters():
        p.requires_grad = not congelar
    modelo.features.train(not congelar)


def parametros_treinaveis(modelo: nn.Module):
    return [p for p in modelo.parameters() if p.requires_grad]
