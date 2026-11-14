"""Estatísticas do dataset: balanceamento das classes, fabricantes e tamanhos.

Uso (na raiz do projeto, depois de scripts.gerar_indice):
    python -m scripts.estatisticas_dataset
Gera:
    results/estatisticas_dataset.txt
    results/balanceamento_treino.png   (data/train = treino + validação)
    results/balanceamento_teste.png    (data/test, 17 pacientes)
"""

import datetime
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src import config
from src.dados import carregar_indice

# Cor = identidade da classe, fixa em todos os gráficos. normal+outros é a classe
# de fundo e fica em cinza; as doenças usam os 3 primeiros slots da paleta.
CORES = {
    config.NORMAL: "#8f8e89",
    "fibrose": "#2a78d6",
    "reabsorção": "#eb6834",
    "vias aéreas": "#1baf7a",
}
TINTA = "#0b0b0b"
TINTA_2 = "#52514e"
GRADE = "#e4e3df"
NOMES_FASE = {"parenquima": "Parênquima (inspiração)", "expiracao": "Expiração"}
CONJUNTOS = ("treino", "validacao", "teste")


def pct(n, total):
    return f"{100 * n / total:5.1f}%" if total else "   -  "


# ------------------------------------------------------------------ texto

def secao(titulo):
    return ["", titulo, "-" * len(titulo)]


def tabela_classes(registros):
    linhas = secao("1. BALANCEAMENTO DAS CLASSES (slices)")
    for fase, classes in config.CLASSES_POR_FASE.items():
        linhas.append(f"\n{NOMES_FASE[fase]}")
        linhas.append(f"  {'classe':<16}" + "".join(f"{c:>18}" for c in (*CONJUNTOS, "data/train total")))
        por_conj = {c: Counter(r.classe for r in registros if r.fase == fase and r.conjunto == c)
                    for c in CONJUNTOS}
        por_conj["data/train total"] = por_conj["treino"] + por_conj["validacao"]
        totais = {c: sum(v.values()) for c, v in por_conj.items()}
        for classe in classes:
            celulas = "".join(
                f"{por_conj[c][classe]:>9} ({pct(por_conj[c][classe], totais[c])})"
                for c in (*CONJUNTOS, "data/train total")
            )
            linhas.append(f"  {classe:<16}{celulas}")
        linhas.append(f"  {'total':<16}" + "".join(f"{totais[c]:>18}" for c in (*CONJUNTOS, "data/train total")))
        for c in ("data/train total", "teste"):
            cont = por_conj[c]
            menor = min(classes, key=lambda k: cont[k])
            if cont[menor]:
                linhas.append(f"  razão {config.NORMAL} : {menor} em {c}: "
                              f"{cont[config.NORMAL] / cont[menor]:.1f} : 1")
    return linhas


def tabela_fabricantes(registros):
    linhas = secao("2. FABRICANTE DO TOMÓGRAFO (pelo prefixo do UID)")
    linhas.append("  siemens = 1.3.12.2.1107.5... · philips = 1.2.840.113704...")
    chaves = sorted({(r.fase, r.classe) for r in registros},
                    key=lambda k: (config.FASES.index(k[0]), config.CLASSES_POR_FASE[k[0]].index(k[1])))
    for conjunto in CONJUNTOS:
        sel = [r for r in registros if r.conjunto == conjunto]
        fab = Counter(r.fabricante for r in sel)
        linhas.append(f"\n  {conjunto}: " + " · ".join(f"{f} {n} ({pct(n, len(sel)).strip()})"
                                                    for f, n in sorted(fab.items())))
        for fase, classe in chaves:
            cont = Counter(r.fabricante for r in sel if r.fase == fase and r.classe == classe)
            if cont.get("philips"):
                linhas.append(f"    {fase}/{classe}: " + ", ".join(f"{f} {n}" for f, n in sorted(cont.items())))
    sessoes = Counter((r.sessao, r.conjunto) for r in registros if r.fabricante == "philips")
    linhas.append("\n  Sessões Philips: " + ", ".join(f"{s} [{c}] {n}" for (s, c), n in sessoes.items()))
    return linhas


def tabela_tamanhos(registros):
    linhas = secao("3. TAMANHO DAS IMAGENS (todas PNG em escala de cinza)")
    cont = Counter((r.conjunto, r.fabricante, f"{r.largura}x{r.altura}") for r in registros)
    for (conj, fab, tam), n in sorted(cont.items(), key=lambda x: CONJUNTOS.index(x[0][0])):
        linhas.append(f"  {conj:<10} {fab:<8} {tam:<8} {n:>6}")
    linhas.append("  Todas são redimensionadas para "
                  f"{config.IMG_SIZE}x{config.IMG_SIZE} nos transforms (src/dados.py).")
    return linhas


def tabela_grupos(registros):
    linhas = secao("4. GRUPOS (pacientes no teste; blocos de exame inferidos do UID no treino)")
    for fase in config.FASES:
        partes = []
        for conjunto in CONJUNTOS:
            grupos = {r.grupo for r in registros if r.fase == fase and r.conjunto == conjunto}
            partes.append(f"{conjunto} {len(grupos)}")
        linhas.append(f"  {fase:<11} " + " · ".join(partes))
    return linhas


def tabela_pacientes(registros):
    linhas = secao("5. TESTE POR PACIENTE (slices; '-' = fase ausente)")
    colunas = [(f, c) for f, cs in config.CLASSES_POR_FASE.items() for c in cs]
    cab = "".join(f"{(f[:4] + '/' + c)[:16]:>17}" for f, c in colunas)
    linhas.append(f"  {'paciente':<10}{cab}{'padrões':>12}")
    teste = [r for r in registros if r.conjunto == "teste"]
    for paciente in sorted({r.paciente for r in teste}):
        cont = Counter((r.fase, r.classe) for r in teste if r.paciente == paciente)
        fases = {f for f, _ in cont}
        celulas = "".join(f"{cont[(f, c)] if f in fases else '-':>17}" for f, c in colunas)
        padroes = [c[:4] for f, c in colunas if c != config.NORMAL and cont[(f, c)]]
        linhas.append(f"  {paciente:<10}{celulas}{' '.join(padroes) or 'nenhum':>12}")
    linhas.append("")
    for f, c in colunas:
        if c != config.NORMAL:
            pacientes = sorted({r.paciente for r in teste if r.fase == f and r.classe == c})
            linhas.append(f"  {c}: {len(pacientes)} pacientes")
    return linhas


# ------------------------------------------------------------------ gráficos

def grafico_balanceamento(registros, conjuntos, titulo, subtitulo, saida):
    fases = list(config.CLASSES_POR_FASE)
    alturas = [len(config.CLASSES_POR_FASE[f]) for f in fases]
    fig, axes = plt.subplots(len(fases), 1, figsize=(8, 4.6), sharex=True,
                             gridspec_kw={"height_ratios": alturas, "hspace": 0.55})
    maximo = max(
        Counter(r.classe for r in registros if r.fase == f and r.conjunto in conjuntos).most_common(1)[0][1]
        for f in fases
    )
    for ax, fase in zip(axes, fases):
        classes = config.CLASSES_POR_FASE[fase]
        cont = Counter(r.classe for r in registros if r.fase == fase and r.conjunto in conjuntos)
        total = sum(cont.values())
        ys = range(len(classes))[::-1]
        ax.barh(list(ys), [cont[c] for c in classes], height=0.55,
                color=[CORES[c] for c in classes], edgecolor="white", linewidth=2)
        for y, c in zip(ys, classes):
            ax.text(cont[c] + maximo * 0.012, y, f"{cont[c]:,}".replace(",", ".") + f"  ({100 * cont[c] / total:.1f}%)",
                    va="center", fontsize=9, color=TINTA)
        ax.set_yticks(list(ys), classes, fontsize=10, color=TINTA)
        ax.set_title(f"{NOMES_FASE[fase]} · {total:,} slices".replace(",", "."),
                     loc="left", fontsize=10.5, color=TINTA, fontweight="bold")
        for lado in ("top", "right", "left"):
            ax.spines[lado].set_visible(False)
        ax.spines["bottom"].set_color(GRADE)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", colors=TINTA_2, labelsize=8.5)
        ax.grid(axis="x", color=GRADE, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(0, maximo * 1.22)
    axes[-1].set_xlabel("número de slices", fontsize=9, color=TINTA_2)
    fig.suptitle(titulo, x=0.02, y=0.995, ha="left", fontsize=13, color=TINTA, fontweight="bold")
    fig.text(0.02, 0.925, subtitulo, ha="left", fontsize=9, color=TINTA_2)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.82, bottom=0.11)
    fig.savefig(saida, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    registros = carregar_indice()
    agora = datetime.datetime.now().strftime("%d/%m/%Y %H:%M")
    linhas = [
        "ESTATÍSTICAS DO DATASET",
        f"Gerado em {agora} por scripts/estatisticas_dataset.py a partir de results/indice_slices.csv",
        f"Split treino/validação: seed {config.SEED}, ~{config.VAL_FRACAO:.0%} para validação, "
        "agrupado por blocos de exame (ver src/dados.py)",
        *tabela_classes(registros),
        *tabela_fabricantes(registros),
        *tabela_tamanhos(registros),
        *tabela_grupos(registros),
        *tabela_pacientes(registros),
    ]
    saida_txt = config.RESULTS_DIR / "estatisticas_dataset.txt"
    saida_txt.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print("\n".join(linhas))

    grafico_balanceamento(
        registros, {"treino", "validacao"},
        "Balanceamento das classes · treino (data/train)",
        "treino + validação, sem cópias aumentadas · porcentagem dentro de cada fase",
        config.RESULTS_DIR / "balanceamento_treino.png",
    )
    grafico_balanceamento(
        registros, {"teste"},
        "Balanceamento das classes · teste (data/test)",
        "17 exames completos · porcentagem dentro de cada fase",
        config.RESULTS_DIR / "balanceamento_teste.png",
    )
    print("\nsalvos: results/estatisticas_dataset.txt, results/balanceamento_treino.png, "
          "results/balanceamento_teste.png")


if __name__ == "__main__":
    main()
