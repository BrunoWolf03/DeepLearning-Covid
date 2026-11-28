# Padrões pós-COVID-19 em TC: resultados das etapas 3 a 8

Bruno Wolf Povoa · PUC-Rio · rascunho de 28/11/2026, para discutir com a orientação.
Os números saem de `results/` e podem ser reproduzidos pelos comandos do README.

## 1. Protocolo

- **Dados.** O treino tem 3.736 slices sem ID de paciente (`data/train`). O teste
  tem 17 pacientes com exames completos (`data/test`). Nenhum slice de paciente de
  teste está no treino.
- **Validação.** A validação sai do treino, agrupada por blocos de exame
  inferidos do UID (D6). Ela serve só para escolher a época, a receita e os
  limiares. **O teste nunca foi usado para escolher nada.**
- **Modelos.** Há um classificador MobileNetV2 (ImageNet) por fase:
  - parênquima: normal+outros / fibrose / reabsorção;
  - expiração: normal+outros / vias aéreas.
- **Seeds e incerteza.** Cada configuração foi treinada com 3 seeds (42, 1, 2).
  O resultado reportado é o ensemble das seeds (média das probabilidades), com o
  desvio-padrão entre seeds. O IC 95% é por bootstrap de **pacientes**, a
  unidade independente.
- **Do slice ao exame.** Um padrão está presente no exame se aparece em pelo
  menos 1 slice. A extensão é a fração de slices com o padrão.

## 2. Nível slice (etapas 4 e 5)

### Receita de fine-tuning

Ao liberar a rede toda (lr 1e-4), a validação piora já na 1ª época. Foram
testadas quatro alternativas:
- só a cabeça, 10 épocas;
- lr 1e-5;
- só os 3 últimos blocos;
- lr 1e-5 com BatchNorm congelado.

| fase | o que aconteceu |
|---|---|
| parênquima | Nenhuma receita superou a época 2, quando só a cabeça foi treinada. Todas empatam em AUC val 0,886. |
| expiração | A receita escolhida pela validação (lr 1e-5, AUC val 0,794) foi a **pior no teste** (AUC 0,772 contra 0,823 da linha de base). |

Com 32 vias aéreas em 4 exames, a validação da expiração **não consegue
ordenar as receitas**: a AUC de validação da linha de base varia de 0,73 a 0,85
só trocando a seed.

### Desbalanceamento (expiração, teste, 3 seeds)

| método | AUC | AUPRC | F1 vias aéreas (limiar val.) |
|---|---|---|---|
| linha de base | **0,823 ± 0,024** | **0,194 ± 0,072** | 0,237 ± 0,028 |
| pesos na loss (escolhido pela validação) | 0,769 ± 0,007 | 0,152 ± 0,017 | 0,219 ± 0,013 |
| sampler balanceado | 0,798 ± 0,027 | 0,151 ± 0,010 | 0,257 ± 0,014 |
| focal loss | 0,743 ± 0,010 | 0,137 ± 0,011 | 0,201 ± 0,013 |
| +600 cópias (controle) | 0,787 ± 0,017 | 0,138 ± 0,012 | 0,230 ± 0,032 |
| +600 da GAN | 0,812 ± 0,002 | 0,154 ± 0,003 | 0,258 ± 0,008 |

Para comparação: a AUPRC de um modelo aleatório é 0,065 (49 de 755 slices).

- **Métodos de desbalanceamento:** nenhum supera a linha de base. As diferenças
  ficam dentro do desvio entre seeds.
- **GAN:** ganha do controle com cópias, mas não da linha de base (D9).
- **Limiar de decisão:** é o que mais muda o resultado.
  - Com o limiar escolhido na validação, a sensibilidade de vias aéreas sobe de
    cerca de 0,09 (argmax) para 0,66 a 0,91, e o F1 da classe dobra.
  - Corrigir o prior para a proporção do exame completo (EM de Saerens, ou
    mesmo o prior verdadeiro) **piora**: zera os positivos.

### Modelos finais (teste, ensemble das 3 seeds)

**Parênquima (linha de base):**
- AUC fibrose 0,825 [0,69–0,90], AUC reabsorção 0,780 [0,67–0,92].
- Por paciente, 40% a 100% dos slices corretos, mediana 67%. O trabalho
  anterior (Cobo Chantong) relata 76% a 100%, mas com outro protocolo.

**Expiração (pesos + limiar da validação 0,057):**
- AUC 0,774 [0,63–0,94], sensibilidade 0,67, precisão 0,14.

## 3. Nível exame (etapas 6 e 7)

Com 17 exames, os intervalos são muito largos. A tabela mostra a AUC por exame
do melhor score de regra, com o ensemble dos modelos finais:

| padrão | exames positivos | regra (top5 / média) | MIL por atenção (LOO) |
|---|---|---|---|
| fibrose | 8/17 | 0,64 [0,31–0,96] | 0,75 [0,46–1,00] |
| reabsorção | 6/17 | 0,76 [0,47–0,98] | 0,33 [0,07–0,64] |
| vias aéreas | 4/16 | 0,75 [0,42–1,00] | 0,29 [0,00–0,64] |

- **Vias aéreas com a linha de base:** usar o modelo de expiração da linha de
  base dá AUC por exame de 0,85 a 0,90 no top5 e no máximo, também com IC largo.
- **MIL por atenção:** treinada com 16 exames, não generaliza. Em dois padrões
  fica abaixo do acaso, e a atenção não se concentra nos slices com o padrão.
  Com tão poucos exames, a agregação por regras é a opção defensável.
- **Extensão (etapa 7):** a correlação entre a fração real de slices com o
  padrão e a fração estimada é fraca (Pearson 0,2 a 0,4). O erro absoluto
  médio é de 0,09 (reabsorção) a 0,25 (fibrose). Ver `extensao.png`. A fração
  de slices também não equivale a porcentagem de volume pulmonar.

## 4. Análise de erros (etapa 8)

### Atalho anatômico (o achado principal)

Cerca de 32% dos slices normal+outros não têm pulmão (abdome, pescoço). O
modelo quase nunca erra nesses cortes. O erro se concentra nos normais com
pulmão:

| | FP em normais sem pulmão | FP em normais com pulmão | AUC (todos os slices → só com pulmão) |
|---|---|---|---|
| parênquima | 0,3% | 46% | fibrose 0,83 → 0,77 · reabsorção 0,78 → 0,70 |
| expiração | 9% | 37% | 0,77 → 0,70 |

O desempenho real em "achar o padrão dentro do pulmão" é menor que a AUC
global. Os erros se concentram no terço médio do exame (62% de erro no
parênquima), onde estão os cortes com mais pulmão.

### Grad-CAM (`gradcam_*.png`)

Na expiração, acertos e falsos positivos de vias aéreas têm o **mesmo** mapa:
coração e mediastino, não o parênquima, onde estaria o aprisionamento aéreo.
O modelo parece reconhecer o nível anatômico do corte mais do que o achado.

### Outros pontos

- **Enquadramento:** as vias aéreas do treino têm mais corpo no quadro
  (fração 0,54, contra 0,44 no teste), ou seja, estão mais ampliadas. É outro
  atalho possível.
- **Intensidade:** a média é igual entre treino e teste, então não é preciso
  normalizar.
- **Pacientes com mais erro:**
  - 2187605: 132 slices de reabsorção, nenhum detectado; 172 cortes preditos
    como fibrose.
  - 2180686: só 4% da reabsorção detectada.
  - 2183017: fibrose quase toda perdida.

## 5. Limitações

- **Teste pequeno:** 17 exames, e só 4 com vias aéreas. Nenhuma diferença entre
  métodos no nível exame tem força estatística.
- **Validação da expiração:** pequena e pouco representativa. Escolhas feitas
  nela (receita, método de balanceamento) não se confirmaram no teste.
- **Treino sem ID de paciente:** os grupos de validação são inferidos do UID.
- **Pendências com os radiologistas (etapa 2):**
  - 2171029 parece misturar dois exames;
  - 2183008 e 2173228 têm slices faltando;
  - 2180738 está incompleto.
- **Infraestrutura:** só CPU. Não foram testadas resolução maior (384/512),
  outras redes (recorte/máscara do pulmão: seção 5b).

## 5b. Experimento: recorte e máscara do pulmão (28/11)

Mesma receita da linha de base, 3 seeds. Imagens geradas por
`scripts/preparar_pulmao.py`:
- **recorte**: caixa em volta do pulmão;
- **máscara**: tudo fora do pulmão zerado.

AUC de slices no teste, ensemble das seeds. "Com pulmão" = só slices com
máscara de pulmão (`../pulmao/auc_com_pulmao.txt`):

| | linha de base | recorte | máscara |
|---|---|---|---|
| fibrose: todos / com pulmão | 0,825 / 0,769 | 0,788 / 0,728 | 0,775 / 0,766 |
| reabsorção: todos / com pulmão | 0,780 / 0,704 | 0,700 / 0,611 | 0,670 / 0,657 |
| vias aéreas: todos / com pulmão | 0,839 / 0,797 | **0,887 / 0,859** | 0,811 / 0,749 |
| vias aéreas: AUC validação (média seeds) | 0,786 | 0,789 | 0,901 |

- **Parênquima:** nenhuma das duas ajuda. A máscara quase elimina o atalho:
  a AUC quase não cai ao tirar os slices sem pulmão. Mas o desempenho dentro
  do pulmão fica igual ou pior. O atalho inflava a AUC global e não
  atrapalhava o aprendizado do padrão.
- **Expiração:** o recorte melhora em tudo no teste, inclusive só com pulmão
  (AUPRC 0,35 contra 0,20). O Grad-CAM (`../pulmao/avaliacao/gradcam_expiracao.png`)
  sai do coração e vai para o pulmão posterior/dependente.
- **Ressalva:** a validação não enxerga esse ganho. Pela validação, a escolhida
  seria a máscara, que é pior no teste. Por isso o modelo final continua o da
  D11. O recorte entra como resultado promissor, a confirmar com mais exames
  de vias aéreas.

## 6. Próximos passos sugeridos

1. **Confirmar o recorte do pulmão na expiração** com mais exames de vias
   aéreas, ou com uma validação maior (seção 5b).
2. **Avaliar sempre também "só slices com pulmão"**, além da AUC global.
3. **Resolver as pendências da etapa 2** com os radiologistas, principalmente
   o caso 2171029.
4. **Conseguir mais exames com vias aéreas.** Exames novos, não cópias nem
   sintéticos: a GAN e o oversampling não ajudaram.
5. **Resolução 384/512** e outras redes, se houver GPU.

## Arquivos

| arquivo | conteúdo |
|---|---|
| `avaliacao_final.txt` | tabela completa com IC, por paciente, matrizes de confusão |
| `../etapa4/comparacao.txt`, `../etapa5/comparacao.txt` | receitas e desbalanceamento (por seed) |
| `../etapa5/limiar_*.txt` | limiar da validação e ajuste de prior |
| `../etapa6/exames.txt`, `../etapa6/mil/mil.txt` | diagnóstico por exame (regras e MIL) |
| `extensao.png`, `atencao_*.png`, `gradcam_*.png`, `matriz_confusao_*.png` | figuras |
| `../gan/comparacao.txt` | experimento da GAN |
| `../intensidade/resumo.txt` | intensidade e fração de pulmão por slice |
