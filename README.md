# DeepLearning-Covid

Classificação de imagens de tomografia de tórax (fibrose, reabsorção, vias aéreas) com PyTorch.

## Ambiente

Python 3.12. Na raiz do projeto:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

- No Ubuntu/Mint o `venv` precisa do pacote do sistema: `sudo apt install python3.12-venv`.
- O `torch` vem com CUDA 12.4 (~3 GB). Para usar a GPU é preciso ter o driver NVIDIA
  instalado no sistema; sem ele roda na CPU.
- Se der `No space left on device` durante a instalação, o `/tmp` é pequeno (tmpfs):
  rode com `TMPDIR=~/.cache/pip-tmp` (crie a pasta antes).

Nos notebooks, escolha o kernel `.venv`.

## Dados

```
data/train/<modalidade>/<classe>/<uid>.png
data/test/<paciente>/<modalidade>/<classe>/<uid>.png
data/excluded/<motivo>/...      # o que foi tirado de train/test (nada é apagado)
```

Modalidades e classes: `parenquima` (`fibrose`, `reabsorção`, `normal+outros`) e
`expiracao` (`vias aéreas`, `normal+outros`).

## Scripts

```bash
# Reorganiza train/test e tira duplicados, aug_ offline, vazamento e rótulos conflitantes.
# Idempotente; gera distribuicao_classes.txt.
.venv/bin/python scripts/organizar_dataset.py --dry-run   # só mostra o que faria
.venv/bin/python scripts/organizar_dataset.py

# Procura repetições por UID e por pixels (só relata); gera duplicados.txt.
.venv/bin/python scripts/verificar_duplicados.py
```

O que é compartilhado entre os dois (classes, modalidades, UID do slice) está em
`scripts/dataset.py`.
