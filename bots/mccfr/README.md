# Trilha MCCFR

Código da trilha MCCFR do COPAS (`docs/PLAN.md`, seção 3.5). Por enquanto cobre a #6: Kuhn e Leduc rodando em OpenSpiel e o dimensionamento que congela a abstração heads-up.

## Ambiente

Python 3.12, a partir da raiz do repositório:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r bots/mccfr/requirements.txt
```

## Testes

```bash
python -m pytest bots/mccfr/tests
```

## Abstração congelada

`abstraction/abstraction_v1.json` é a fonte única dos parâmetros da abstração (`ABSTRACTION_VERSION`, buckets por street, grade de ações, teto de raises, stack e blinds). O código lê os valores com `bots.mccfr.abstraction.config.load_abstraction()` e confere a versão com `check_version(expected)`, que falha quando as versões divergem. Ninguém deve copiar esses números para o código.

## Reproduzir os números da #6

```bash
bash bots/mccfr/scripts/reproduce_sizing.sh
```

O script roda todas as medições com seeds fixas e grava as saídas em `artifacts/`, que fica fora do git. No fim, gera `artifacts/sizing/report.md`, que é o texto colado na issue. Leva alguns minutos, a maior parte nas 3 execuções de 10^6 iterações no Leduc.

| Script | Mede |
|---|---|
| `scripts/small_games.py` | NashConv por iteração de CFR, ES-MCCFR e DCFR em Kuhn e Leduc (CSV em `artifacts/small_games/`) |
| `scripts/leduc_target.py` | Alvo de exploitability no Leduc pela regra fixa: pior NashConv final de ES-MCCFR com 10^6 iterações e seeds 0, 1 e 2, arredondado para cima com 2 algarismos significativos |
| `scripts/count_infosets.py` | Nós de decisão e infosets do heads-up abstrato, com buckets e teto de raises como parâmetros |
| `scripts/time_per_iter.py` | Tempo por iteração do ES-MCCFR C++ do OpenSpiel no HUNL fchpa |
| `scripts/bucket_cost.py` | Custo de calcular E[HS] com eval7 por street e por iteração |
| `scripts/memory.py` | Bytes por infostate do solver do OpenSpiel e memória projetada de treino e do blueprint |
| `scripts/sizing_report.py` | Junta tudo em `artifacts/sizing/report.md` |

Os tempos dependem da máquina. O relatório registra CPU, versões e commit.
