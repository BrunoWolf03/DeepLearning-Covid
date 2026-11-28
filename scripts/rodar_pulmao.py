"""Experimento recorte/máscara do pulmão: mesma receita da linha de base, 3 seeds.

    python -m scripts.rodar_pulmao --fila expiracao
    python -m scripts.rodar_pulmao --fila parenquima

Requer data/preproc/ (python -m scripts.preparar_pulmao). Reiniciável.
Saída: results/pulmao_recorte/, results/pulmao_mascara/; log em results/pulmao/pipeline_<fila>.txt
"""

import argparse
import sys

from scripts import rodar_etapas_4_5 as base
from src import config

VARIANTES = {"pulmao_recorte": ["--preproc", "recorte"], "pulmao_mascara": ["--preproc", "mascara"]}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fila", required=True, choices=config.FASES)
    p.add_argument("--threads", type=int, default=3)
    a = p.parse_args()
    base.PASTA = config.RESULTS_DIR / "pulmao"
    base.PASTA.mkdir(parents=True, exist_ok=True)
    base.log(a.fila, "=== início ===")
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    for seed in base.SEEDS:
        for nome, args in VARIANTES.items():
            base.treinar(a.fila, nome, a.fila, seed, args, a.threads)
    base.log(a.fila, "=== fila concluída ===")


if __name__ == "__main__":
    main()
