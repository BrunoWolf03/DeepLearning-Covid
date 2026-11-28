"""Etapas 4 (receita de fine-tuning, 3 seeds) e 5 (desbalanceamento), sem supervisão.

Reiniciável: cada treino é pulado se results/<nome>/<fase>_seed<N>/metricas.json existe.

    python -m scripts.rodar_etapas_4_5 --fila expiracao
    python -m scripts.rodar_etapas_4_5 --fila parenquima

Fila expiração (validação pequena e ruidosa: 32 vias aéreas, AUC de 0,73 a 0,85
entre seeds na linha de base -> a busca usa 3 seeds):
  1. receitas x seeds 42, 1, 2
  2. escolhe a receita de maior AUC média na VALIDAÇÃO -> results/etapa4/escolha_expiracao.json
  3. etapa 5 com a receita escolhida, 3 seeds: pesos na loss, sampler balanceado, focal loss
Fila parênquima (validação maior, 426 slices):
  1. receitas com seed 42
  2. escolhe pela AUC de validação -> results/etapa4/escolha_parenquima.json
  3. receita escolhida com seeds 1 e 2

Log: results/etapa4/pipeline_<fila>.txt
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from src import config

PY = sys.executable
SEEDS = [42, 1, 2]
RECEITAS = {
    "linha_base": [],                                                 # cabeça 3 ép. + FT total lr 1e-4
    "etapa4/cabeca10": ["--epocas-cabeca", "10", "--epocas", "0"],    # só a cabeça
    "etapa4/lr1e-5": ["--lr", "1e-5", "--epocas", "20"],              # FT total, lr 10x menor
    "etapa4/ult3": ["--descongelar", "3", "--epocas", "20"],          # FT só dos 3 últimos blocos
    "etapa4/lr1e-5_bn": ["--lr", "1e-5", "--epocas", "20", "--bn-congelado"],  # FT total, BN com médias do ImageNet
}
ETAPA5 = {
    "etapa5/pesos": ["--perda", "pesos"],
    "etapa5/sampler": ["--sampler"],
    "etapa5/focal": ["--perda", "focal"],
}
PASTA = config.RESULTS_DIR / "etapa4"


def log(fila, msg):
    linha = f"{time.strftime('%d/%m %H:%M:%S')} {msg}"
    print(linha, flush=True)
    with open(PASTA / f"pipeline_{fila}.txt", "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def treinar(fila, nome, fase, seed, args, threads):
    pasta = config.RESULTS_DIR / nome / f"{fase}_seed{seed}"
    if (pasta / "metricas.json").exists():
        log(fila, f"já existe: {nome} {fase} seed {seed}")
        return
    pasta.mkdir(parents=True, exist_ok=True)
    cmd = ["scripts.treinar_linha_base", "--fase", fase, "--seed", str(seed), "--nome", nome, *args]
    log(fila, "rodando: " + " ".join(cmd))
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    inicio = time.time()
    with open(pasta / "stdout.txt", "w", encoding="utf-8") as f:
        r = subprocess.run([PY, "-u", "-m", *cmd], cwd=config.ROOT, stdout=f, stderr=subprocess.STDOUT, env=env)
    log(fila, f"  -> código {r.returncode} · {(time.time() - inicio) / 60:.1f} min")


def auc_val(nome, fase, seeds):
    v = []
    for s in seeds:
        arq = config.RESULTS_DIR / nome / f"{fase}_seed{s}" / "metricas.json"
        if arq.exists():
            v.append(json.loads(arq.read_text(encoding="utf-8"))["validacao"]["auc_macro"])
    return v


def escolher(fila, fase, seeds):
    tabela = {nome: auc_val(nome, fase, seeds) for nome in RECEITAS}
    tabela = {k: v for k, v in tabela.items() if v}
    escolhida = max(tabela, key=lambda k: np.mean(tabela[k]))
    resumo = {"fase": fase, "seeds": seeds, "criterio": "maior AUC macro média na validação",
              "auc_val": {k: {"media": float(np.mean(v)), "valores": v} for k, v in tabela.items()},
              "escolhida": escolhida, "args": RECEITAS[escolhida]}
    (PASTA / f"escolha_{fase}.json").write_text(json.dumps(resumo, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in tabela.items():
        log(fila, f"  {k:<18} AUC val {np.mean(v):.3f}  {[round(x, 3) for x in v]}")
    log(fila, f"receita escolhida ({fase}): {escolhida}")
    return escolhida


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fila", required=True, choices=config.FASES)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    PASTA.mkdir(parents=True, exist_ok=True)
    fila, fase = a.fila, a.fila
    log(fila, "=== início ===")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)

    if fase == "expiracao":
        for seed in SEEDS:
            for nome, args in RECEITAS.items():
                treinar(fila, nome, fase, seed, args, a.threads)
        escolhida = escolher(fila, fase, SEEDS)
        base = RECEITAS[escolhida]
        for seed in SEEDS:
            for nome, args in ETAPA5.items():
                treinar(fila, nome, fase, seed, base + args, a.threads)
    else:
        for nome, args in RECEITAS.items():
            treinar(fila, nome, fase, 42, args, a.threads)
        escolhida = escolher(fila, fase, [42])
        for seed in SEEDS[1:]:
            treinar(fila, escolhida, fase, seed, RECEITAS[escolhida], a.threads)
    log(fila, "=== fila concluída ===")


if __name__ == "__main__":
    main()
