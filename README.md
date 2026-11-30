# Padrões pulmonares pós-COVID-19 em TC com IA

Mestrado PUC-Rio · Bruno Wolf Povoa · Orientação: Karla Figueiredo
Continuação de Cobo Chantong (2023), FCM-UERJ.

Classificação de padrões pós-COVID (fibrose, reabsorção, vias aéreas) em
tomografias de tórax, com avaliação por paciente em exames completos.
O roteiro e o andamento estão em [PLANO_DO_PROJETO.txt](PLANO_DO_PROJETO.txt).

## Estrutura

```
data/
  train/<fase>/<classe>/*.png              base de treino (sem ID de paciente)
  test/<paciente>/<fase>/<classe>/*.png    17 exames completos (teste)
  excluded/<motivo>/...                    o que saiu na limpeza (nada é apagado)
src/
  config.py      caminhos, classes por fase, seed, hiperparâmetros
  dados.py       índice de slices, split treino/validação, transforms, Dataset
  modelos.py     MobileNetV2 pré-treinada com cabeça nova
  treino.py      transfer learning em 2 etapas + early stopping
  avaliacao.py   predição, métricas por slice e por paciente, gráficos
  agregacao.py   leitura das predições, ensemble de seeds, ajuste de prior/limiar, slice -> exame
  gan.py         GAN condicional 128 px (experimento de vias aéreas sintéticas)
scripts/
  gerar_indice.py          gera results/indice_slices.csv
  visualizar_amostras.py   grade de imagens por classe após os transforms
  estatisticas_dataset.py  balanceamento, fabricantes e tamanhos (txt + gráficos)
  intensidade.py           etapa 3: intensidade, fundo e fração de pulmão por slice
  treinar_linha_base.py    etapas 4-5: treina e avalia uma fase (receitas, perdas, sampler, reforço)
  rodar_etapas_4_5.py      roda a busca da receita (etapa 4) e o desbalanceamento (etapa 5)
  treinar_gan.py, gerar_sinteticos.py, comparar_reforco.py, rodar_experimento_gan.py
                           experimento da GAN (etapa 5, decisão D9)
  ajustar_limiar.py        etapa 5: limiar da validação e ajuste de prior (EM) sem retreinar
  agregar_exames.py        etapas 6a e 7: diagnóstico por exame (regras) e extensão
  mil_atencao.py           etapa 6b: MIL por atenção, leave-one-out nos exames
  avaliacao_final.py       etapa 8: tabela final com IC bootstrap, Grad-CAM, análise de erros
  comparar_final.py        comparação PAREADA de dois modelos finais (IC da diferença; D15)
  preparar_pulmao.py, rodar_pulmao.py, auc_com_pulmao.py
                           recorte/máscara do pulmão (D12); --caixas salva a caixa do recorte
  experimento_vazamento.py split aleatório por slice x agrupado por exame (D13)
  experimento_contexto.py  entrada 2,5D: slices z-1, z, z+1 como canais (D14)
  organizar_dataset.py     limpeza/organização de data/ (já executada; --dry-run só mostra)
  verificar_duplicados.py  procura repetições por UID e por pixels (só relata)
  dataset.py               classes, modalidades e UID do slice usados pelos dois acima
results/                   saídas (índice, figuras, métricas)
```

Fases e classes (um modelo por fase):

| fase       | classes                                  |
|------------|------------------------------------------|
| parenquima | normal+outros, fibrose, reabsorção       |
| expiracao  | normal+outros, vias aéreas               |

## Como rodar

Use sempre o ambiente `.venv` (Python 3.12) e rode os scripts a partir da raiz do projeto.
No Linux, ative com `source .venv/bin/activate`. No Ubuntu/Mint, o `venv` precisa de
`sudo apt install python3.12-venv`. Se der `No space left on device` no `pip install`,
use `TMPDIR=~/.cache/pip-tmp` (crie a pasta antes).

```bash
.venv\Scripts\activate                  # Windows
pip install -r requirements.txt
python -m scripts.gerar_indice          # índice + split treino/validação/teste
python -m scripts.visualizar_amostras   # results/amostras_<fase>.png
python -m scripts.estatisticas_dataset  # results/estatisticas_dataset.txt + balanceamento_*.png
python -m scripts.treinar_linha_base --fase expiracao   # results/linha_base/expiracao_seed42/
```

Pipeline completo (CPU: algumas horas; cada passo pula o que já existe):

```bash
python -m scripts.intensidade                                  # etapa 3
python -m scripts.rodar_etapas_4_5 --fila expiracao            # etapas 4 e 5 (pode rodar em paralelo
python -m scripts.rodar_etapas_4_5 --fila parenquima           #   com a outra fila)
python -m scripts.rodar_experimento_gan                        # etapa 5: GAN (opcional, ~4 h)
python -m scripts.ajustar_limiar --fase expiracao --nomes <modelos...>
python -m scripts.agregar_exames --parenquima <modelo> --expiracao <modelo>   # etapas 6a e 7
python -m scripts.mil_atencao   --parenquima <modelo> --expiracao <modelo>    # etapa 6b
python -m scripts.avaliacao_final --parenquima <modelo> --expiracao <modelo>  # etapa 8
python -m scripts.comparar_final --fase expiracao --novo <modelo> --base <modelos...>
```

Experimentos de 29/11 (cada um com `treinar --fila <fase>`, reiniciável; não rode mais de
3 filas de treino ao mesmo tempo com 16 GB de RAM: o fine-tuning simultâneo esgota a memória):

```bash
python -m scripts.experimento_vazamento splits | treinar --fila <fase> | vizinhanca | comparar
python -m scripts.preparar_pulmao --caixas      # caixas do recorte (necessário para 2,5D + recorte)
python -m scripts.experimento_contexto treinar --fila <fase> | vizinhos | comparar
```

Saídas: `results/vazamento/` (splits, treinos `aleatorio/` e `agrupado/`, `vizinhanca.txt`,
`comparacao.txt/.png`) e `results/contexto25d/` (treinos, `vizinhos.txt`, `comparacao.txt/.png`,
`auc_com_pulmao.txt`, Grad-CAM em `avaliacao*/`). `auc_com_pulmao` aceita `--saida` e `--bracos`.

Parâmetros opcionais de `treinar_linha_base` (o padrão mantém a linha de base):

| parâmetro | o que faz |
|---|---|
| `--contexto k` | entrada 2,5D: canais = slices z-k, z, z+k da mesma fase e paciente/bloco (0 = escala de cinza replicada) |
| `--dist-vizinho d` | 2,5D: vizinho aceito se \|dz\| <= k + d - 1 (padrão 3); sem vizinho, replica o slice central |
| `--split <csv>` | redefine treino/validacao/teste_interno do pool `data/train` da fase (uid, conjunto) e avalia também o teste interno |
| `--preproc recorte` | com `--contexto`, recorta os 3 canais com a caixa do slice central (`results/pulmao/caixas_recorte.csv`) |

`<modelo>` é o nome da pasta em `results/` (por exemplo `linha_base` ou
`etapa4/cabeca10`). Os modelos finais escolhidos e o resumo dos resultados estão
em `results/final/` (parênquima `linha_base`, expiração `contexto25d/recorte`, D15). O
final anterior (expiração `etapa5/pesos`, D11) está em `results/final_d11/`. Para refazer:

```bash
python -m scripts.avaliacao_final --parenquima linha_base --expiracao contexto25d/recorte     --comparar-expiracao linha_base etapa5/pesos pulmao_recorte contexto25d
python -m scripts.comparar_final --fase expiracao --novo contexto25d/recorte     --base etapa5/pesos linha_base pulmao_recorte contexto25d
```

No código:

```python
from src.dados import criar_loaders
datasets, loaders = criar_loaders("parenquima")   # treino, validacao, teste
```

## Observações

- Os nomes dos arquivos são UIDs DICOM. O contador no fim do UID ordena os
  slices no eixo z, e o prefixo identifica a sessão do tomógrafo. Detalhes em
  `src/dados.py`.
- A validação sai de `data/train`, agrupada por blocos de exame inferidos do
  UID. Ela serve para early stopping. O resultado final é sempre no teste, por paciente.
- O treino roda em CPU por enquanto (a GPU local é AMD, sem CUDA).
