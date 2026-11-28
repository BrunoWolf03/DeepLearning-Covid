"""GAN condicional por classe para gerar slices sintéticos (foco: vias aéreas).

Ideia (como Frid-Adar et al., 2018, mas condicional): treinar uma GAN com os
slices de TREINO da fase de expiração (as duas classes) e gerar imagens novas da
classe rara (vias aéreas) para reforçar o treino do classificador.

Por que condicional e não uma GAN só com as 175 imagens de vias aéreas?
  A anatomia (tórax, mediastino, ossos, mesa) é a mesma nas duas classes. Com a
  condição de classe, o gerador aprende essa estrutura com ~950 imagens e a
  diferença entre as classes vem da projeção do discriminador (Miyato &
  Koyama, 2018).

Escolhas para poucos dados e CPU:
  - resolução baixa (128 por padrão); o classificador usa 224 de qualquer jeito
  - discriminador com spectral norm + hinge loss (estável)
  - DiffAugment (Zhao et al., 2020): a MESMA augmentation diferenciável nas
    imagens reais e falsas antes do discriminador, para ele não decorar as 175
  - EMA dos pesos do gerador (as amostras do EMA são bem mais limpas)
  - batches balanceados entre as classes
  - sem flip horizontal (o coração ficaria do lado errado)

Regra de ouro do projeto: a GAN só vê slices com conjunto == "treino". As
imagens geradas só entram no treino do classificador.
"""

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn
from torch.nn.utils import spectral_norm

# ------------------------------------------------------------------ dados


def carregar_imagens(registros, tamanho: int) -> torch.Tensor:
    """Lê os PNG em escala de cinza, redimensiona e devolve tensor [N, 1, H, W] em [-1, 1]."""
    imgs = []
    for r in registros:
        with Image.open(r.path) as im:
            im = im.convert("L").resize((tamanho, tamanho), Image.BICUBIC)
            imgs.append(np.asarray(im, dtype=np.float32))
    x = torch.from_numpy(np.stack(imgs))[:, None] / 127.5 - 1.0
    return x


# ------------------------------------------------------------------ DiffAugment


def diff_augment(x: torch.Tensor, translacao: float = 0.125, cutout: float = 0.25) -> torch.Tensor:
    """Brilho/contraste + translação + cutout, diferenciáveis (Zhao et al., 2020)."""
    n = x.size(0)
    # brilho e contraste leves
    x = x + (torch.rand(n, 1, 1, 1, device=x.device) - 0.5) * 0.4
    media = x.mean(dim=[1, 2, 3], keepdim=True)
    x = (x - media) * (torch.rand(n, 1, 1, 1, device=x.device) * 0.5 + 0.75) + media
    # translação com preenchimento de "fundo" (-1 = preto)
    h, w = x.shape[2:]
    sh, sw = int(h * translacao + 0.5), int(w * translacao + 0.5)
    dy = torch.randint(-sh, sh + 1, (n, 1, 1), device=x.device)
    dx = torch.randint(-sw, sw + 1, (n, 1, 1), device=x.device)
    gy, gx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
    gy = torch.clamp(gy[None] + dy + 1, 0, h + 1)
    gx = torch.clamp(gx[None] + dx + 1, 0, w + 1)
    xp = F.pad(x, [1, 1, 1, 1], value=-1.0)
    x = xp[torch.arange(n, device=x.device)[:, None, None], 0, gy, gx][:, None]
    # cutout
    ch, cw = int(h * cutout + 0.5), int(w * cutout + 0.5)
    cy = torch.randint(0, h + (1 - ch % 2), (n, 1, 1), device=x.device)
    cx = torch.randint(0, w + (1 - cw % 2), (n, 1, 1), device=x.device)
    gy, gx = torch.meshgrid(torch.arange(ch, device=x.device), torch.arange(cw, device=x.device), indexing="ij")
    gy = torch.clamp(gy[None] + cy - ch // 2, 0, h - 1)
    gx = torch.clamp(gx[None] + cx - cw // 2, 0, w - 1)
    mascara = torch.ones(n, h, w, device=x.device)
    mascara[torch.arange(n, device=x.device)[:, None, None], gy, gx] = 0
    return x * mascara[:, None] + (-1.0) * (1 - mascara[:, None])


# ------------------------------------------------------------------ redes


def _canais(tamanho: int, base: int):
    """Canais por resolução: 4x4 -> tamanho, dobrando a resolução a cada bloco."""
    n_blocos = int(math.log2(tamanho)) - 2
    return [min(base * 2 ** (n_blocos - i), 512) for i in range(n_blocos + 1)]


class BNCondicional(nn.Module):
    """BatchNorm com ganho e viés por classe (BigGAN / Miyato & Koyama)."""

    def __init__(self, canais, n_classes):
        super().__init__()
        self.bn = nn.BatchNorm2d(canais, affine=False)
        self.ganho = nn.Embedding(n_classes, canais)
        self.vies = nn.Embedding(n_classes, canais)
        nn.init.ones_(self.ganho.weight)
        nn.init.zeros_(self.vies.weight)

    def forward(self, x, y):
        return self.bn(x) * self.ganho(y)[:, :, None, None] + self.vies(y)[:, :, None, None]


class BlocoG(nn.Module):
    def __init__(self, c_in, c_out, n_classes):
        super().__init__()
        self.bn1 = BNCondicional(c_in, n_classes)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.bn2 = BNCondicional(c_out, n_classes)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.atalho = nn.Conv2d(c_in, c_out, 1)

    def forward(self, x, y):
        h = F.interpolate(F.relu(self.bn1(x, y)), scale_factor=2)
        h = self.conv2(F.relu(self.bn2(self.conv1(h), y)))
        return h + self.atalho(F.interpolate(x, scale_factor=2))


class Gerador(nn.Module):
    def __init__(self, tamanho=128, z_dim=128, n_classes=2, base=32):
        super().__init__()
        self.z_dim, self.n_classes, self.tamanho = z_dim, n_classes, tamanho
        canais = _canais(tamanho, base)
        self.linear = nn.Linear(z_dim, 4 * 4 * canais[0])
        self.blocos = nn.ModuleList(BlocoG(a, b, n_classes) for a, b in zip(canais, canais[1:]))
        self.bn = nn.BatchNorm2d(canais[-1])
        self.saida = nn.Conv2d(canais[-1], 1, 3, padding=1)
        self.c0 = canais[0]

    def forward(self, z, y):
        h = self.linear(z).view(-1, self.c0, 4, 4)
        for bloco in self.blocos:
            h = bloco(h, y)
        return torch.tanh(self.saida(F.relu(self.bn(h))))


class Discriminador(nn.Module):
    """CNN com convoluções strided + spectral norm ("standard CNN" do SNGAN) e projeção da classe.

    1ª versão (residual com avg-pool, 6 níveis, 16 canais): o sinal se apagava
    dentro da rede (saída ~0,01 para qualquer entrada, inclusive ruído) e o
    discriminador parava de aprender na iteração ~150. Ver REGISTRO DE DECISÕES.
    """

    def __init__(self, tamanho=128, n_classes=2, base=32):
        super().__init__()
        n_down = int(math.log2(tamanho)) - 2  # até 4x4
        canais = [1] + [min(base * 2 ** (i + 1), 512) for i in range(n_down)]
        camadas = []
        for a, b in zip(canais, canais[1:]):
            camadas += [spectral_norm(nn.Conv2d(a, b, 4, stride=2, padding=1)), nn.LeakyReLU(0.1)]
        camadas += [spectral_norm(nn.Conv2d(canais[-1], canais[-1], 3, padding=1)), nn.LeakyReLU(0.1)]
        self.blocos = nn.Sequential(*camadas)
        self.linear = spectral_norm(nn.Linear(canais[-1] * 16, 1))
        self.embed = spectral_norm(nn.Embedding(n_classes, canais[-1] * 16))

    def forward(self, x, y):
        h = self.blocos(x).flatten(1)
        return self.linear(h).squeeze(1) + (self.embed(y) * h).sum(1)


# ------------------------------------------------------------------ treino


class TreinadorGAN:
    """Hinge loss + DiffAugment + EMA do gerador."""

    def __init__(self, tamanho=128, n_classes=2, base=32, z_dim=128, lr_g=2e-4, lr_d=2e-4, ema=0.999,
                 device="cpu"):
        self.G = Gerador(tamanho, z_dim, n_classes, base).to(device)
        self.D = Discriminador(tamanho, n_classes, base).to(device)
        self.G_ema = copy.deepcopy(self.G).eval()
        for p in self.G_ema.parameters():
            p.requires_grad_(False)
        self.opt_g = torch.optim.Adam(self.G.parameters(), lr=lr_g, betas=(0.5, 0.999))
        self.opt_d = torch.optim.Adam(self.D.parameters(), lr=lr_d, betas=(0.5, 0.999))
        self.ema, self.z_dim, self.n_classes, self.device = ema, z_dim, n_classes, device

    def passo(self, x_real, y_real):
        """Um passo de D e um de G. Retorna dict com as losses e as saídas médias de D."""
        n = x_real.size(0)
        z = torch.randn(n, self.z_dim, device=self.device)
        # Discriminador
        with torch.no_grad():
            x_falso = self.G(z, y_real)
        d_real = self.D(diff_augment(x_real), y_real)
        d_falso = self.D(diff_augment(x_falso), y_real)
        loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_falso).mean()
        self.opt_d.zero_grad(set_to_none=True)
        loss_d.backward()
        self.opt_d.step()
        # Gerador
        z = torch.randn(n, self.z_dim, device=self.device)
        loss_g = -self.D(diff_augment(self.G(z, y_real)), y_real).mean()
        self.opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        self.opt_g.step()
        self._atualizar_ema()
        return {"loss_d": loss_d.item(), "loss_g": loss_g.item(),
                "d_real": d_real.mean().item(), "d_falso": d_falso.mean().item()}

    @torch.no_grad()
    def _atualizar_ema(self):
        for p_ema, p in zip(self.G_ema.parameters(), self.G.parameters()):
            p_ema.lerp_(p, 1 - self.ema)
        for b_ema, b in zip(self.G_ema.buffers(), self.G.buffers()):
            b_ema.copy_(b)

    def estado(self):
        return {"G": self.G.state_dict(), "D": self.D.state_dict(), "G_ema": self.G_ema.state_dict(),
                "opt_g": self.opt_g.state_dict(), "opt_d": self.opt_d.state_dict()}

    def carregar(self, estado):
        self.G.load_state_dict(estado["G"])
        self.D.load_state_dict(estado["D"])
        self.G_ema.load_state_dict(estado["G_ema"])
        self.opt_g.load_state_dict(estado["opt_g"])
        self.opt_d.load_state_dict(estado["opt_d"])


@torch.no_grad()
def gerar(G, n, classe: int, z_dim=128, batch=64, device="cpu", seed=0):
    """n imagens da classe, como array uint8 [n, H, W] (0-255)."""
    G.eval()
    gerador = torch.Generator(device="cpu").manual_seed(seed)
    saida = []
    for i in range(0, n, batch):
        k = min(batch, n - i)
        z = torch.randn(k, z_dim, generator=gerador).to(device)
        y = torch.full((k,), classe, dtype=torch.long, device=device)
        x = G(z, y)
        saida.append(((x[:, 0] + 1) * 127.5).clamp(0, 255).round().byte().cpu().numpy())
    return np.concatenate(saida)
