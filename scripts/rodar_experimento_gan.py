"""Roda o experimento da GAN inteiro, sem supervisão, e pode ser reiniciado.

Cada passo é pulado se a saída dele já existe, então é seguro rodar de novo
depois de uma queda (o treino da GAN retoma do último checkpoint).

    python -m scripts.rodar_experimento_gan

Passos:
  1. GAN (results/gan/expiracao_128): espera terminar; se o processo morreu
     (log parado há > 15 min sem "fim"), retoma com --continuar
  2. gerar_sinteticos (1000 por classe) + avaliação da GAN
  3. classificadores da expiração, 3 seeds cada:
       linha_base   (seed 42 já existe)
       replicar600  (+600 cópias das vias aéreas reais: controle)
       gan600       (+600 vias aéreas sintéticas)
  4. comparar_reforco -> results/gan/comparacao.txt / .png

Log: results/gan/pipeline_log.txt
"""

import subprocess
import sys
import time

from src import config

PY = sys.executable
GAN_ARGS = ["--nome", "expiracao_128", "--base", "16", "--tamanho", "128", "--iters", "5000", "--a-cada", "500"]
PASTA_GAN = config.RESULTS_DIR / "gan" / "expiracao_128"
LOG = config.RESULTS_DIR / "gan" / "pipeline_log.txt"
SEEDS = [42, 1, 2]
BRACOS = {
    "linha_base": [],
    "replicar600": ["--extra", "replicar", "--n-extra", "600"],
    "gan600": ["--extra", "gan", "--n-extra", "600"],
}


def log(msg):
    linha = f"{time.strftime('%d/%m %H:%M:%S')} {msg}"
    print(linha, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(linha + "\n")


def rodar(args, saida_txt):
    log("rodando: " + " ".join(args))
    with open(saida_txt, "w", encoding="utf-8") as f:
        r = subprocess.run([PY, "-u", "-m", *args], cwd=config.ROOT, stdout=f, stderr=subprocess.STDOUT)
    log(f"  -> código {r.returncode} (saída em {saida_txt.relative_to(config.ROOT)})")
    return r.returncode == 0


def gan_terminou():
    log_gan = PASTA_GAN / "log.txt"
    return log_gan.exists() and "fim · checkpoint" in log_gan.read_text(encoding="utf-8")


def esperar_gan():
    tentativas = 0
    while not gan_terminou():
        log_gan = PASTA_GAN / "log.txt"
        parado = time.time() - log_gan.stat().st_mtime if log_gan.exists() else 1e9
        if parado > 15 * 60:
            tentativas += 1
            if tentativas > 3:
                raise RuntimeError("GAN falhou 3 vezes; ver results/gan/stdout_gan*.txt")
            extra = ["--continuar"] if (PASTA_GAN / "gan.pt").exists() else []
            rodar(["scripts.treinar_gan", *GAN_ARGS, *extra],
                  config.RESULTS_DIR / "gan" / f"stdout_gan_retomada{tentativas}.txt")
        else:
            time.sleep(60)
    log("GAN terminada")


def main():
    LOG.parent.mkdir(parents=True, exist_ok=True)
    log("=== início do pipeline ===")
    if sys.platform == "win32":  # não deixar o Windows suspender enquanto o pipeline roda
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # CONTINUOUS | SYSTEM_REQUIRED
    esperar_gan()

    if not (PASTA_GAN / "avaliacao.txt").exists() or \
            (PASTA_GAN / "avaliacao.txt").stat().st_mtime < (PASTA_GAN / "gan.pt").stat().st_mtime:
        if not rodar(["scripts.gerar_sinteticos", "--nome", "expiracao_128", "--n", "1000"],
                     config.RESULTS_DIR / "gan" / "stdout_sinteticos.txt"):
            raise RuntimeError("gerar_sinteticos falhou")

    for seed in SEEDS:  # seed por fora: ao fim de cada rodada já há uma comparação completa
        for nome, extra in BRACOS.items():
            pasta = config.RESULTS_DIR / nome / f"expiracao_seed{seed}"
            if (pasta / "metricas.json").exists():
                log(f"já existe: {nome} seed {seed}")
                continue
            rodar(["scripts.treinar_linha_base", "--fase", "expiracao", "--seed", str(seed), "--nome", nome, *extra],
                  config.RESULTS_DIR / "gan" / f"stdout_{nome}_seed{seed}.txt")
        rodar(["scripts.comparar_reforco"], config.RESULTS_DIR / "gan" / "stdout_comparacao.txt")
    log("=== pipeline concluído ===")


if __name__ == "__main__":
    main()
