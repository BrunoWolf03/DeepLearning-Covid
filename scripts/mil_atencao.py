"""Etapa 6b: MIL por atenção (Ilse et al., 2018) no nível de exame.

    python -m scripts.mil_atencao --parenquima linha_base --expiracao linha_base [--seed-modelo 42] [--saida etapa6/mil]

1. Extrai as features (1280-d, global average pooling) de cada slice do TESTE com o
   backbone do classificador de slices (congelado), seed --seed-modelo.
   Cache: results/<--saida>/features_<fase>_<nome>_seed<N>.npz
2. Bolsa = slices de um exame numa fase. Rótulos (multilabel):
     parênquima -> [fibrose, reabsorção];  expiração -> [vias aéreas]
   (exames sem a fase, como 2192067 sem expiração, ficam fora daquela fase)
3. Gated attention MIL, avaliado por LEAVE-ONE-OUT nos exames (16 treinam, 1 testa),
   repetido com 5 seeds; a probabilidade do exame é a média das repetições.
4. AUC por exame com IC por bootstrap e comparação com o top5 da agregação por regras (6a).
5. Mapas de atenção (do modelo LOO que NÃO viu o exame) ao longo do eixo z.

Saída: results/<--saida>/mil.txt (padrão etapa6/mil), atencao_<fase>.png, mil_exames.csv
"""

import argparse
import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src import config
from src.agregacao import carregar, ensemble, rotulos_exame
from src.dados import SliceDataset, carregar_indice, filtrar, transform_avaliacao
from src.modelos import criar_mobilenetv2

SAIDA = config.RESULTS_DIR / "etapa6" / "mil"  # redefinida por --saida em main()
REPETICOES = 5


@torch.no_grad()
def extrair(fase, nome, seed):
    cache = SAIDA / f"features_{fase}_{nome.replace('/', '_')}_seed{seed}.npz"
    if cache.exists():
        d = np.load(cache, allow_pickle=False)
        return d["feats"], d["paciente"], d["ordem_z"], d["y"]
    pasta = config.RESULTS_DIR / nome / f"{fase}_seed{seed}"
    cfg = json.loads((pasta / "config.json").read_text(encoding="utf-8"))
    modelo = criar_mobilenetv2(len(cfg["classes"]), pretreinado=False)
    modelo.load_state_dict(torch.load(pasta / "modelo.pt", map_location="cpu", weights_only=True))
    modelo.eval()
    regs = filtrar(carregar_indice(), conjunto="teste")
    if cfg.get("preproc", "nenhum") != "nenhum":
        import dataclasses
        regs = [dataclasses.replace(r, caminho=f"data/preproc/{cfg['preproc']}/{r.uid}.png") for r in regs]
    ds = SliceDataset(regs, fase, transform_avaliacao())
    feats = []
    for x, _ in DataLoader(ds, batch_size=64, num_workers=2):
        f = modelo.features(x)
        feats.append(nn.functional.adaptive_avg_pool2d(f, 1).flatten(1).numpy())
    feats = np.concatenate(feats).astype(np.float32)
    regs = ds.registros
    paciente = np.array([r.paciente for r in regs])
    ordem_z = np.array([r.ordem_z for r in regs])
    y = np.array(ds.rotulos())
    np.savez_compressed(cache, feats=feats, paciente=paciente, ordem_z=ordem_z, y=y)
    return feats, paciente, ordem_z, y


class AtencaoMIL(nn.Module):
    """Gated attention MIL: h = W x; a = softmax(w^T (tanh(V h) * sigm(U h))); z = sum a h."""

    def __init__(self, d_in=1280, d=128, d_att=64, n_saidas=1, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in, d), nn.ReLU(), nn.Dropout(dropout))
        self.V, self.U = nn.Linear(d, d_att), nn.Linear(d, d_att)
        self.w = nn.Linear(d_att, n_saidas)       # uma atenção por padrão
        self.cls = nn.ModuleList([nn.Linear(d, 1) for _ in range(n_saidas)])

    def forward(self, x):                          # x: [n_slices, d_in]
        h = self.proj(x)
        a = torch.softmax(self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))), dim=0)  # [n, k]
        z = a.T @ h                                # [k, d]
        logits = torch.cat([c(z[k:k + 1]) for k, c in enumerate(self.cls)]).squeeze(1)
        return logits, a


def treinar_mil(bolsas, rotulos, n_saidas, seed, epocas=40):
    torch.manual_seed(seed)
    m = AtencaoMIL(n_saidas=n_saidas)
    opt = torch.optim.Adam(m.parameters(), lr=2e-4, weight_decay=1e-3)
    rng = np.random.default_rng(seed)
    for _ in range(epocas):
        m.train()
        for i in rng.permutation(len(bolsas)):
            logits, _ = m(bolsas[i])
            loss = nn.functional.binary_cross_entropy_with_logits(logits, rotulos[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
    m.eval()
    return m


def auc_boot(y, s, rng, n=2000):
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, s)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(roc_auc_score(y[i], s[i]))
    return auc, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--parenquima", default="linha_base")
    p.add_argument("--expiracao", default="linha_base")
    p.add_argument("--seed-modelo", type=int, default=42)
    p.add_argument("--saida", default="etapa6/mil", help="pasta em results/ (saídas e cache de features)")
    a = p.parse_args()
    global SAIDA
    SAIDA = config.RESULTS_DIR / a.saida
    SAIDA.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    texto = [f"MIL POR ATENÇÃO (6b) · features do classificador seed {a.seed_modelo} · LOO nos exames · "
             f"{REPETICOES} repetições", f"modelos: parênquima {a.parenquima} · expiração {a.expiracao}", ""]
    linhas_csv = []
    for fase, nome in (("parenquima", a.parenquima), ("expiracao", a.expiracao)):
        feats, paciente, ordem_z, y = extrair(fase, nome, a.seed_modelo)
        classes = config.CLASSES_POR_FASE[fase]
        padroes = [c for c in classes if c != config.NORMAL]
        pacs = sorted(np.unique(paciente))
        media, dp = feats.mean(0), feats.std(0) + 1e-6
        bolsas, rot, zs, ys = [], [], [], []
        for pac in pacs:
            m = paciente == pac
            o = np.argsort(ordem_z[m])
            bolsas.append(torch.tensor((feats[m][o] - media) / dp))
            ys.append(y[m][o])
            zs.append(ordem_z[m][o])
            rot.append(torch.tensor([float((y[m] == classes.index(c)).any()) for c in padroes]))
        Y = torch.stack(rot).numpy()

        probs = np.zeros((len(pacs), len(padroes)))
        atencoes = [np.zeros((len(b), len(padroes))) for b in bolsas]
        for rep in range(REPETICOES):
            for i in range(len(pacs)):
                treino = [j for j in range(len(pacs)) if j != i]
                mod = treinar_mil([bolsas[j] for j in treino], [rot[j] for j in treino], len(padroes), seed=rep)
                with torch.no_grad():
                    logits, att = mod(bolsas[i])
                probs[i] += torch.sigmoid(logits).numpy() / REPETICOES
                atencoes[i] += att.numpy() / REPETICOES
            print(fase, "repetição", rep + 1, flush=True)

        # comparação com a agregação por regras (top5 do ensemble)
        ens = ensemble(carregar(nome, fase, "teste"))
        for k, padrao in enumerate(padroes):
            i_c = classes.index(padrao)
            top5 = np.array([np.sort(ens.probs[ens.paciente == pac, i_c])[::-1][:5].mean() for pac in pacs])
            auc, lo, hi = auc_boot(Y[:, k], probs[:, k], rng)
            auc_r, lo_r, hi_r = auc_boot(Y[:, k], top5, rng)
            pred = probs[:, k] >= 0.5
            sens, espec = pred[Y[:, k] == 1].mean(), (~pred[Y[:, k] == 0]).mean()
            texto.append(f"== {padrao}: {int(Y[:, k].sum())} de {len(pacs)} exames")
            texto.append(f"  MIL atenção   AUC {auc:.3f} [{lo:.2f}-{hi:.2f}] · limiar 0,5: sens {sens:.2f} "
                         f"espec {espec:.2f} bal. {(sens + espec) / 2:.2f}")
            texto.append(f"  regras top5   AUC {auc_r:.3f} [{lo_r:.2f}-{hi_r:.2f}]")
            # atenção nos slices do padrão: fração da atenção que cai em slices com o padrão
            frac_att = [atencoes[i][ys[i] == i_c, k].sum() for i in range(len(pacs)) if Y[i, k]]
            frac_slices = [(ys[i] == i_c).mean() for i in range(len(pacs)) if Y[i, k]]
            texto.append(f"  exames positivos: atenção nos slices do padrão {np.mean(frac_att):.2f} "
                         f"(fração de slices com o padrão {np.mean(frac_slices):.2f}; >1x = a atenção acha o padrão)")
            for i, pac in enumerate(pacs):
                linhas_csv.append({"fase": fase, "padrao": padrao, "paciente": pac, "tem": int(Y[i, k]),
                                   "p_mil": round(float(probs[i, k]), 4), "top5_regras": round(float(top5[i]), 4)})
            texto.append("")

        # mapas de atenção
        fig, axes = plt.subplots(len(pacs), 1, figsize=(10, 0.75 * len(pacs) + 1), sharex=False)
        for ax, pac, att, yy, Yi in zip(axes, pacs, atencoes, ys, Y):
            x = np.arange(len(att))
            for k, padrao in enumerate(padroes):
                cor = ["#eb6834", "#1baf7a"][k] if fase == "parenquima" else "#2a78d6"
                ax.plot(x, att[:, k] * len(att), color=cor, lw=1.3, label=padrao)
                marca = yy == classes.index(padrao)
                ax.scatter(x[marca], np.full(marca.sum(), -0.4 - 0.4 * k), s=4, color=cor, marker="s")
            ax.set_ylabel(pac, rotation=0, ha="right", fontsize=7, va="center")
            ax.set_yticks([])
            ax.tick_params(axis="x", labelsize=6)
            ax.spines[["top", "right", "left"]].set_visible(False)
        axes[0].legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
        axes[0].set_title(f"{fase} · atenção (x nº de slices; 1 = uniforme) ao longo do eixo z · "
                          f"quadrados = slices com o padrão (rótulo real)", loc="left", fontsize=9)
        fig.tight_layout()
        fig.savefig(SAIDA / f"atencao_{fase}.png", dpi=120, facecolor="white")
        plt.close(fig)

    (SAIDA / "mil.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    with open(SAIDA / "mil_exames.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas_csv[0]))
        w.writeheader()
        w.writerows(linhas_csv)
    print("\n".join(texto))


if __name__ == "__main__":
    main()
