"""Índice de slices, split treino/validação, transforms e Dataset.

Sobre os nomes dos arquivos (UIDs DICOM)
----------------------------------------
Siemens (1.3.12.2.1107.5...): o último bloco tem 29 dígitos:
    "30000" + "0" + AAMMDD + hhmmss + 2 dígitos  (20 primeiros = SESSÃO)
    + contador global de 9 dígitos              (CONTADOR)
  - A sessão é uma corrida do tomógrafo e pode conter vários pacientes.
  - Dentro de uma série, o contador é contínuo e segue a ordem anatômica (eixo z):
    slices vizinhos no contador são ~5-10x mais parecidos que em ordem aleatória.
  - Pacientes diferentes na mesma sessão ficam separados por >= 61 no contador.
Philips (1.2.840.113704...): "<...>.<timestamp unix>.<contador>". A sessão é o
  dia do timestamp. São só 80 slices do treino (768x768).

O treino não tem ID de paciente. Para o split treino/validação, cada sessão é
quebrada em BLOCOS (exames aproximados): slices consecutivos no contador ficam no
mesmo bloco enquanto a distância entre eles for <= LIMIAR_BLOCO. No treino, as
distâncias dentro de um exame são quase todas <= 20 e entre exames costumam ser
> 60 (no teste, a menor distância entre pacientes da mesma sessão é 61). O limiar
de 150 erra para o lado seguro: pode juntar dois pacientes num bloco, mas
dificilmente divide um paciente em dois.
"""

import csv
import datetime
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms

from src import config

SIEMENS = "1.3.12.2.1107.5"
PHILIPS = "1.2.840.113704"
TAM_SESSAO_SIEMENS = 20
LIMIAR_BLOCO = 150


@dataclass
class Slice:
    caminho: str        # relativo à raiz do projeto, com "/"
    origem: str         # "train" ou "test" (pasta em data/)
    conjunto: str       # "treino", "validacao" ou "teste"
    paciente: str       # ID do paciente (vazio no treino)
    grupo: str          # paciente no teste; bloco "<sessão>_b<n>" no treino
    fase: str           # "parenquima" ou "expiracao"
    classe: str
    uid: str
    fabricante: str     # "siemens" ou "philips"
    sessao: str
    contador: int       # ordena os slices no eixo z dentro de uma série
    ordem_z: int        # posição 0..n-1 dentro de (grupo, fase), pelo contador
    largura: int
    altura: int

    @property
    def path(self) -> Path:
        return config.ROOT / self.caminho


def interpretar_uid(uid: str):
    """Retorna (fabricante, sessão, contador) a partir do UID do slice."""
    prefixo, ultimo = uid.rsplit(".", 1)
    if uid.startswith(SIEMENS):
        return "siemens", ultimo[:TAM_SESSAO_SIEMENS], int(ultimo[TAM_SESSAO_SIEMENS:])
    if uid.startswith(PHILIPS):
        timestamp = int(prefixo.rsplit(".", 1)[1])
        dia = datetime.datetime.fromtimestamp(timestamp, datetime.timezone.utc).strftime("%Y%m%d")
        return "philips", f"philips_{dia}", timestamp * 100_000 + int(ultimo)
    raise ValueError(f"UID com formato desconhecido: {uid}")


# ------------------------------------------------------------------ índice

def construir_indice(seed: int = config.SEED, val_fracao: float = config.VAL_FRACAO):
    """Varre data/train e data/test e devolve a lista de Slice, já com o split."""
    registros = []
    for path in sorted(config.TRAIN_DIR.glob("*/*/*.png")):
        fase, classe = path.parts[-3], path.parts[-2]
        registros.append(_novo_slice(path, "train", "", fase, classe))
    for path in sorted(config.TEST_DIR.glob("*/*/*/*.png")):
        paciente, fase, classe = path.parts[-4], path.parts[-3], path.parts[-2]
        registros.append(_novo_slice(path, "test", paciente, fase, classe))

    for r in registros:
        if r.classe not in config.CLASSES_POR_FASE[r.fase]:
            raise ValueError(f"Classe {r.classe!r} inesperada na fase {r.fase}: {r.caminho}")

    _agrupar_blocos([r for r in registros if r.origem == "train"])
    _preencher_ordem_z(registros)
    for fase in config.FASES:
        dividir_treino_validacao(
            [r for r in registros if r.origem == "train" and r.fase == fase], seed, val_fracao
        )
    return registros


def _novo_slice(path: Path, origem, paciente, fase, classe):
    uid = path.stem
    fabricante, sessao, contador = interpretar_uid(uid)
    with Image.open(path) as im:
        largura, altura = im.size
    return Slice(
        caminho=path.relative_to(config.ROOT).as_posix(),
        origem=origem,
        conjunto="teste" if origem == "test" else "treino",
        paciente=paciente,
        grupo=paciente if origem == "test" else sessao,
        fase=fase,
        classe=classe,
        uid=uid,
        fabricante=fabricante,
        sessao=sessao,
        contador=contador,
        ordem_z=-1,
        largura=largura,
        altura=altura,
    )


def _agrupar_blocos(registros, limiar: int = LIMIAR_BLOCO):
    """Define grupo = "<sessão>_b<n>" quebrando a sessão onde o contador salta > limiar.

    Só vale para Siemens. Na Philips o "contador" inclui o timestamp de cada slice,
    então os saltos não indicam troca de exame: a sessão inteira vira um grupo só.
    """
    por_sessao = defaultdict(list)
    for r in registros:
        if r.fabricante == "philips":
            r.grupo = r.sessao
        else:
            por_sessao[(r.sessao, r.fase)].append(r)
    for (sessao, _), lista in por_sessao.items():
        lista.sort(key=lambda r: r.contador)
        bloco = 0
        for anterior, r in zip([None, *lista], lista):
            if anterior is not None and r.contador - anterior.contador > limiar:
                bloco += 1
            r.grupo = f"{sessao}_b{bloco}"


def _preencher_ordem_z(registros):
    por_serie = defaultdict(list)
    for r in registros:
        por_serie[(r.origem, r.grupo, r.fase)].append(r)
    for serie in por_serie.values():
        for posicao, r in enumerate(sorted(serie, key=lambda r: r.contador)):
            r.ordem_z = posicao


def dividir_treino_validacao(registros, seed: int, val_fracao: float):
    """Marca conjunto="validacao" num subconjunto de grupos (blocos), estratificado.

    Usa StratifiedGroupKFold e escolhe o fold em que a fração de CADA classe que
    vai para a validação fica mais perto de val_fracao.
    """
    rotulos = [r.classe for r in registros]
    grupos = [r.grupo for r in registros]
    n_splits = max(2, round(1 / val_fracao))
    kfold = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    total = Counter(rotulos)

    melhor, melhor_erro = None, float("inf")
    for _, idx_val in kfold.split(np.zeros(len(registros)), rotulos, grupos):
        contagem = Counter(rotulos[i] for i in idx_val)
        erro = max(abs(contagem[c] / total[c] - val_fracao) for c in total)
        if erro < melhor_erro:
            melhor, melhor_erro = idx_val, erro
    for i in melhor:
        registros[i].conjunto = "validacao"


def salvar_indice(registros, caminho: Path = config.INDICE_CSV):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[campo.name for campo in fields(Slice)])
        writer.writeheader()
        writer.writerows(asdict(r) for r in registros)


def carregar_indice(caminho: Path = config.INDICE_CSV):
    """Lê o CSV gerado por scripts/gerar_indice.py."""
    if not caminho.exists():
        raise FileNotFoundError(f"{caminho} não existe. Rode: python -m scripts.gerar_indice")
    inteiros = {"contador", "ordem_z", "largura", "altura"}
    with open(caminho, newline="", encoding="utf-8") as f:
        return [
            Slice(**{k: int(v) if k in inteiros else v for k, v in linha.items()})
            for linha in csv.DictReader(f)
        ]


def slices_sinteticos(pasta: Path, fase: str, classe: str, n: int):
    """Os n primeiros PNG (ordem do nome) de uma pasta de imagens geradas, como Slice de treino.

    Só entram no conjunto "treino": nunca na validação nem no teste.
    """
    arquivos = sorted(Path(pasta).glob("*.png"))
    if len(arquivos) < n:
        raise ValueError(f"{pasta} tem {len(arquivos)} imagens, pedido {n}")
    saida = []
    for i, path in enumerate(arquivos[:n]):
        with Image.open(path) as im:
            largura, altura = im.size
        saida.append(Slice(caminho=path.resolve().relative_to(config.ROOT).as_posix(), origem="sintetico",
                           conjunto="treino", paciente="", grupo="sintetico", fase=fase, classe=classe,
                           uid=path.stem, fabricante="gan", sessao="", contador=i, ordem_z=i,
                           largura=largura, altura=altura))
    return saida


def replicar(registros, n: int):
    """n cópias extras dos registros, em ciclo (controle de oversampling: mesmo nº que os sintéticos)."""
    return [registros[i % len(registros)] for i in range(n)]


def filtrar(registros, fase=None, conjunto=None, paciente=None):
    return [
        r for r in registros
        if (fase is None or r.fase == fase)
        and (conjunto is None or r.conjunto == conjunto)
        and (paciente is None or r.paciente == paciente)
    ]


# ------------------------------------------------------------------ transforms

def transform_treino(img_size: int = config.IMG_SIZE):
    """Augmentation online, como em Cobo Chantong (2023): crop, rotação e translação."""
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.RandomResizedCrop(img_size, scale=(0.8, 1.0), ratio=(0.95, 1.05)),
        transforms.RandomAffine(degrees=10, translate=(0.05, 0.05)),
        transforms.ToTensor(),
        transforms.Normalize(config.MEDIA_IMAGENET, config.DP_IMAGENET),
    ])


def transform_avaliacao(img_size: int = config.IMG_SIZE):
    return transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(config.MEDIA_IMAGENET, config.DP_IMAGENET),
    ])


def desnormalizar(tensor: torch.Tensor):
    """Tensor normalizado (3, H, W) -> array (H, W) em [0, 1] para exibir."""
    media = torch.tensor(config.MEDIA_IMAGENET).view(3, 1, 1)
    dp = torch.tensor(config.DP_IMAGENET).view(3, 1, 1)
    return (tensor * dp + media).clamp(0, 1)[0].numpy()


# ------------------------------------------------------------------ Dataset

class SliceDataset(Dataset):
    """Slices de uma fase. Retorna (imagem, rótulo); rótulo = índice em CLASSES_POR_FASE."""

    def __init__(self, registros, fase: str, transform=None):
        self.registros = [r for r in registros if r.fase == fase]
        self.classes = config.CLASSES_POR_FASE[fase]
        self.classe_para_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

    def __len__(self):
        return len(self.registros)

    def __getitem__(self, i):
        r = self.registros[i]
        with Image.open(r.path) as im:
            imagem = im.convert("L")
        if self.transform:
            imagem = self.transform(imagem)
        return imagem, self.classe_para_idx[r.classe]

    def rotulos(self):
        return [self.classe_para_idx[r.classe] for r in self.registros]

    def contagem(self):
        return Counter(r.classe for r in self.registros)


def criar_loaders(fase: str, registros=None, batch_size: int = config.BATCH_SIZE,
                  num_workers: int = config.NUM_WORKERS, seed: int = config.SEED,
                  sampler_balanceado: bool = False):
    """DataLoaders de treino, validação e teste de uma fase.

    sampler_balanceado: o treino é sorteado com reposição (WeightedRandomSampler),
    com peso 1/frequência da classe, então cada batch tem as classes ~iguais.
    A época continua com o mesmo nº de amostras do treino.
    """
    registros = registros if registros is not None else carregar_indice()
    datasets = {
        "treino": SliceDataset(filtrar(registros, conjunto="treino"), fase, transform_treino()),
        "validacao": SliceDataset(filtrar(registros, conjunto="validacao"), fase, transform_avaliacao()),
        "teste": SliceDataset(filtrar(registros, conjunto="teste"), fase, transform_avaliacao()),
    }
    gerador = torch.Generator().manual_seed(seed)
    sampler = None
    if sampler_balanceado:
        rot = datasets["treino"].rotulos()
        freq = Counter(rot)
        sampler = WeightedRandomSampler([1.0 / freq[r] for r in rot], num_samples=len(rot),
                                        replacement=True, generator=gerador)
    loaders = {
        nome: DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(nome == "treino" and sampler is None),
            sampler=sampler if nome == "treino" else None,
            generator=gerador if nome == "treino" and sampler is None else None,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
        )
        for nome, ds in datasets.items()
    }
    return datasets, loaders
