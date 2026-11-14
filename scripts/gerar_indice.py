"""Gera results/indice_slices.csv (um slice por linha, com split treino/validação/teste).

Uso (na raiz do projeto):
    python -m scripts.gerar_indice
"""

import argparse
from collections import Counter

from src import config
from src.dados import construir_indice, salvar_indice


def resumo(registros):
    linhas = []
    for fase in config.FASES:
        linhas.append(f"\n{fase.upper()}")
        classes = config.CLASSES_POR_FASE[fase]
        linhas.append(f"  {'conjunto':<11}{'grupos':>7}" + "".join(f"{c:>15}" for c in classes))
        for conjunto in ("treino", "validacao", "teste"):
            sel = [r for r in registros if r.fase == fase and r.conjunto == conjunto]
            cont = Counter(r.classe for r in sel)
            grupos = len({r.grupo for r in sel})
            linhas.append(f"  {conjunto:<11}{grupos:>7}" + "".join(f"{cont[c]:>15}" for c in classes))
    fab = Counter((r.origem, r.fabricante) for r in registros)
    tam = Counter((r.origem, f"{r.largura}x{r.altura}") for r in registros)
    linhas.append(f"\nFabricante: {dict(fab)}")
    linhas.append(f"Tamanhos:   {dict(tam)}")
    return "\n".join(linhas)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=config.SEED)
    parser.add_argument("--val-fracao", type=float, default=config.VAL_FRACAO)
    args = parser.parse_args()

    registros = construir_indice(seed=args.seed, val_fracao=args.val_fracao)
    salvar_indice(registros)
    print(f"{len(registros)} slices -> {config.INDICE_CSV.relative_to(config.ROOT)}")
    print(resumo(registros))


if __name__ == "__main__":
    main()
