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
scripts/
  treinar_linha_base.py    etapa 4: treina e avalia uma fase
  gerar_indice.py          gera results/indice_slices.csv
  visualizar_amostras.py   grade de imagens por classe após os transforms
  estatisticas_dataset.py  balanceamento, fabricantes e tamanhos (txt + gráficos)
organizar_dataset.py       limpeza/organização de data/ (já executada)
verificar_duplicados.py    procura repetições por UID e por pixels
results/                   saídas (índice, figuras, métricas)
```

Fases e classes (um modelo por fase):

| fase       | classes                                  |
|------------|------------------------------------------|
| parenquima | normal+outros, fibrose, reabsorção       |
| expiracao  | normal+outros, vias aéreas               |

## Como rodar

Use sempre o ambiente `.venv` e rode os scripts a partir da raiz do projeto:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
python -m scripts.gerar_indice          # índice + split treino/validação/teste
python -m scripts.visualizar_amostras   # results/amostras_<fase>.png
python -m scripts.estatisticas_dataset  # results/estatisticas_dataset.txt + balanceamento_*.png
python -m scripts.treinar_linha_base --fase expiracao   # results/linha_base/expiracao_seed42/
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
