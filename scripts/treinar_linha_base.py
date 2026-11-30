"""Etapa 4: linha de base MobileNetV2 por fase (nível slice).

Uso (na raiz do projeto):
    python -m scripts.treinar_linha_base --fase expiracao
    python -m scripts.treinar_linha_base --fase parenquima --seed 1
    python -m scripts.treinar_linha_base --fase expiracao --limite 64 --epocas 1 --nome teste_fumaca
    # reforço de vias aéreas no treino (etapa 5, experimento da GAN):
    python -m scripts.treinar_linha_base --fase expiracao --nome gan600 --extra gan --n-extra 600
    python -m scripts.treinar_linha_base --fase expiracao --nome replicar600 --extra replicar --n-extra 600
    # entrada 2,5D (canais = slices z-1, z, z+1), com ou sem o recorte do pulmão:
    python -m scripts.treinar_linha_base --fase expiracao --nome contexto25d --contexto 1
    python -m scripts.treinar_linha_base --fase expiracao --nome contexto25d/recorte --contexto 1 --preproc recorte
    # split alternativo do pool data/train (experimento de vazamento):
    python -m scripts.treinar_linha_base --fase expiracao --nome vazamento/aleatorio \
        --split results/vazamento/split_aleatorio_expiracao.csv

Saída em results/<nome>/<fase>_seed<seed>/:
    config.json, log.txt, historico.csv/.png, modelo.pt (fora do git),
    predicoes_validacao.csv, predicoes_teste.csv, metricas.json, metricas.txt,
    metricas_paciente.csv, matriz_confusao_teste.png
    com --split: também predicoes_teste_interno.csv e metricas["teste_interno"]
"""

import argparse
import csv
import dataclasses
import json
import random
import time

import torch
from torch import nn

from src import config
from src.avaliacao import (metricas_por_paciente, metricas_slice, plot_historico, plot_matriz_confusao,
                           prever, salvar_csv, salvar_predicoes, texto_metricas)
from src.dados import carregar_caixas, carregar_indice, criar_loaders, replicar, slices_sinteticos
from src.modelos import criar_mobilenetv2
from src.treino import FocalLoss, pesos_inverso_frequencia, treinar


CAIXAS_RECORTE = config.RESULTS_DIR / "pulmao" / "caixas_recorte.csv"


def limitar(registros, n, seed, conjuntos=("treino", "validacao", "teste")):
    """Amostra até n slices por (fase, conjunto), para testes rápidos."""
    rng = random.Random(seed)
    saida = []
    for fase in config.FASES:
        for conjunto in conjuntos:
            sel = [r for r in registros if r.fase == fase and r.conjunto == conjunto]
            saida += rng.sample(sel, min(n, len(sel)))
    return saida


def aplicar_split(registros, fase, caminho):
    """Troca o `conjunto` dos slices de data/train da fase pelo do CSV (uid, conjunto).

    O CSV vem de scripts/experimento_vazamento.py: treino / validacao / teste_interno.
    O teste (data/test) não muda.
    """
    with open(config.ROOT / caminho, newline="", encoding="utf-8") as f:
        mapa = {l["uid"]: l["conjunto"] for l in csv.DictReader(f)}
    saida = []
    for r in registros:
        if r.origem == "train" and r.fase == fase:
            if r.uid not in mapa:
                raise ValueError(f"{r.uid} não está em {caminho}")
            r = dataclasses.replace(r, conjunto=mapa[r.uid])
        saida.append(r)
    return saida


def resumo_vizinhos(ds):
    """% de slices sem vizinho (anterior, posterior, nenhum) e com vizinho de outra classe, por classe."""
    out = {}
    for c in ds.classes:
        idx = [i for i, r in enumerate(ds.registros) if r.classe == c]
        if not idx:
            continue
        ant = [ds.vizinhos[i][0] is None for i in idx]
        pos = [ds.vizinhos[i][1] is None for i in idx]
        outra = [any(j is not None and ds.registros[j].classe != c for j in ds.vizinhos[i]) for i in idx]
        out[c] = {"n": len(idx), "sem_anterior": sum(ant) / len(idx), "sem_posterior": sum(pos) / len(idx),
                  "sem_nenhum": sum(a and b for a, b in zip(ant, pos)) / len(idx),
                  "vizinho_outra_classe": sum(outra) / len(idx)}
    return out


def main():
    p = argparse.ArgumentParser(description="Linha de base MobileNetV2 por fase.")
    p.add_argument("--fase", required=True, choices=config.FASES)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--nome", default="linha_base")
    p.add_argument("--epocas-cabeca", type=int, default=3)
    p.add_argument("--epocas", type=int, default=30, help="máximo de épocas de fine-tuning")
    p.add_argument("--paciencia", type=int, default=6)
    p.add_argument("--lr-cabeca", type=float, default=1e-3)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=config.BATCH_SIZE)
    p.add_argument("--workers", type=int, default=config.NUM_WORKERS)
    p.add_argument("--limite", type=int, default=0, help="usar só N slices por conjunto (teste rápido)")
    p.add_argument("--extra", choices=["nenhum", "gan", "replicar"], default="nenhum",
                   help="reforço da classe rara no TREINO: imagens da GAN ou cópias das reais (controle)")
    p.add_argument("--n-extra", type=int, default=0, help="quantas imagens extras da classe rara")
    p.add_argument("--descongelar", type=int, default=0,
                   help="fine-tuning só dos N últimos blocos da MobileNetV2 (0 = rede toda)")
    p.add_argument("--bn-congelado", action="store_true",
                   help="BatchNorm em modo eval no fine-tuning (mantém as médias do ImageNet)")
    p.add_argument("--dropout", type=float, default=0.2, help="dropout antes da última camada")
    p.add_argument("--perda", choices=["ce", "pesos", "focal", "focal_pesos"], default="ce",
                   help="ce; ce com pesos 1/frequência; focal loss (gamma 2); focal com pesos")
    p.add_argument("--sampler", action="store_true", help="WeightedRandomSampler (batches balanceados)")
    p.add_argument("--preproc", choices=["nenhum", "recorte", "mascara"], default="nenhum",
                   help="usar as imagens de data/preproc/<variante>/ (scripts/preparar_pulmao.py)")
    p.add_argument("--pasta-sinteticos", default="data/sintetico/expiracao_128/vias aéreas")
    p.add_argument("--contexto", type=int, default=0,
                   help="2,5D: canais = slices z-k, z, z+k com k = contexto (0 = escala de cinza nos 3 canais)")
    p.add_argument("--dist-vizinho", type=int, default=3,
                   help="2,5D: vizinho aceito se |dz| <= contexto + dist-vizinho - 1 (senão replica o central)")
    p.add_argument("--split", default="",
                   help="CSV (uid, conjunto) que redefine treino/validacao/teste_interno do pool data/train da fase")
    args = p.parse_args()
    if args.contexto and args.preproc == "mascara":
        p.error("--contexto com --preproc mascara não implementado (a máscara de cada vizinho é diferente)")

    saida = config.RESULTS_DIR / args.nome / f"{args.fase}_seed{args.seed}"
    saida.mkdir(parents=True, exist_ok=True)
    arquivo_log = open(saida / "log.txt", "w", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        arquivo_log.write(msg + "\n")
        arquivo_log.flush()

    config.set_seed(args.seed)
    registros = carregar_indice()
    extras_aval = ()
    if args.split:
        registros = aplicar_split(registros, args.fase, args.split)
        extras_aval = ("teste_interno",)
    if args.limite:
        registros = limitar(registros, args.limite, args.seed, ("treino", "validacao", "teste", *extras_aval))
    caixas = None
    if args.preproc != "nenhum" and args.contexto:
        # 2,5D + recorte: lê as imagens originais e recorta os 3 canais com a caixa do slice central
        caixas = carregar_caixas(CAIXAS_RECORTE)
    elif args.preproc != "nenhum":
        registros = [dataclasses.replace(r, caminho=f"data/preproc/{args.preproc}/{r.uid}.png") for r in registros]
    if args.extra != "nenhum" and args.n_extra > 0:
        rara = config.CLASSES_POR_FASE[args.fase][-1]
        if args.extra == "gan":
            extras = slices_sinteticos(config.ROOT / args.pasta_sinteticos, args.fase, rara, args.n_extra)
        else:
            reais = [r for r in registros if r.fase == args.fase and r.conjunto == "treino" and r.classe == rara]
            extras = replicar(reais, args.n_extra)
        registros = registros + extras
    datasets, loaders = criar_loaders(args.fase, registros, batch_size=args.batch,
                                      num_workers=args.workers, seed=args.seed,
                                      sampler_balanceado=args.sampler, contexto=args.contexto,
                                      dist_max=args.dist_vizinho, caixas=caixas, conjuntos_extra=extras_aval)
    classes = datasets["treino"].classes
    info = {
        **vars(args), "classes": classes, "img_size": config.IMG_SIZE, "device": str(config.DEVICE),
        "n": {k: len(d) for k, d in datasets.items()},
        "contagem": {k: dict(d.contagem()) for k, d in datasets.items()},
    }
    if args.contexto:
        info["vizinhos"] = {k: resumo_vizinhos(d) for k, d in datasets.items()}
    (saida / "config.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"fase {args.fase} · seed {args.seed} · device {config.DEVICE} · threads {torch.get_num_threads()}")
    for k, d in datasets.items():
        log(f"  {k:<10} {len(d):>5} slices {dict(d.contagem())}")
        if args.contexto:
            for c, v in info["vizinhos"][k].items():
                log(f"      {c:<15} sem vizinho: anterior {v['sem_anterior']:.1%} · posterior "
                    f"{v['sem_posterior']:.1%} · nenhum {v['sem_nenhum']:.1%} · "
                    f"vizinho de outra classe {v['vizinho_outra_classe']:.1%}")

    inicio = time.time()
    modelo = criar_mobilenetv2(len(classes), dropout=args.dropout)
    pesos = pesos_inverso_frequencia(datasets["treino"].rotulos(), len(classes))
    criterio = {"ce": nn.CrossEntropyLoss(), "pesos": nn.CrossEntropyLoss(weight=pesos),
                "focal": FocalLoss(2.0), "focal_pesos": FocalLoss(2.0, pesos)}[args.perda]
    if args.perda != "ce":
        log(f"perda {args.perda} · pesos de classe {[round(float(w), 3) for w in pesos]}")
    modelo, historico, melhor_epoca = treinar(
        modelo, loaders, classes, epocas_cabeca=args.epocas_cabeca, epocas_ft=args.epocas,
        lr_cabeca=args.lr_cabeca, lr_ft=args.lr, paciencia=args.paciencia, criterio=criterio,
        n_livres=args.descongelar, bn_congelado=args.bn_congelado, log=log)
    log(f"tempo de treino: {(time.time() - inicio) / 60:.1f} min")
    torch.save(modelo.state_dict(), saida / "modelo.pt")
    salvar_csv(saida / "historico.csv", historico)
    plot_historico(historico, saida / "historico.png")

    # Avaliação com o melhor modelo
    resultados = {"melhor_epoca": melhor_epoca}
    for nome in ("validacao", "teste", *extras_aval):
        probs, y = prever(modelo, loaders[nome])
        pred = probs.argmax(1)
        regs = datasets[nome].registros
        salvar_predicoes(saida / f"predicoes_{nome}.csv", regs, probs, classes)
        resultados[nome] = metricas_slice(y, pred, classes, probs)
        if nome == "teste":
            por_paciente = metricas_por_paciente(regs, y, pred, classes)
            salvar_csv(saida / "metricas_paciente.csv", por_paciente)
            resultados["teste_por_paciente"] = por_paciente
            plot_matriz_confusao(resultados[nome]["matriz_confusao"], classes,
                                 f"{args.fase} · teste (slices)", saida / "matriz_confusao_teste.png")

    texto = [texto_metricas("VALIDAÇÃO", resultados["validacao"]), ""]
    for nome in extras_aval:
        texto += [texto_metricas(f"{nome.upper()} (do pool data/train, split {args.split})", resultados[nome]), ""]
    texto += [texto_metricas("TESTE (17 pacientes, slices)", resultados["teste"]), "",
              "TESTE POR PACIENTE (% de slices corretos)"]
    for linha in resultados["teste_por_paciente"]:
        doencas = " ".join(f"{c}: {linha[f'real_{c}']}->{linha[f'pred_{c}']}"
                           for c in classes if c != config.NORMAL)
        texto.append(f"  {linha['paciente']}  {linha['pct_corretos']:6.1%}  (n={linha['n']:>3})  "
                     f"real->predito  {doencas}")
    pcts = [linha["pct_corretos"] for linha in resultados["teste_por_paciente"]]
    texto.append(f"  faixa: {min(pcts):.1%} a {max(pcts):.1%} · mediana "
                 f"{sorted(pcts)[len(pcts) // 2]:.1%}")
    (saida / "metricas.txt").write_text("\n".join(texto) + "\n", encoding="utf-8")
    (saida / "metricas.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=2), encoding="utf-8")
    log("\n" + "\n".join(texto))
    log(f"\nresultados em {saida.relative_to(config.ROOT)}")
    arquivo_log.close()


if __name__ == "__main__":
    main()
