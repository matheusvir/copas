# COPAS (COmpetitive Poker Agent System)

## Bot de imitação

Com o ambiente virtual e o arquivo PHH em `data/raw/poker-hand-histories.zip`,
gere o recorte balanceado por número de jogadores e street:

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.dataset \
  --source data/raw/poker-hand-histories.zip \
  --per-stratum 1500 \
  --seed 42
```

O padrão seleciona até 1.500 decisões em cada combinação de N (2, 3 e 6) e
street (pré-flop, flop, turn e river), totalizando até 18 mil exemplos. PHH com
cartas próprias censuradas para o jogador da decisão são ignorados. A fração
de sizing é o total de fichas adicionado dividido pelo pote anterior à ação.

Treine o MLP e gere as métricas de validação, mantendo mãos inteiras fora do
treino ou da validação:

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.model --seed 42
```

O dataset, o modelo e as métricas são gravados em `data/processed/`,
`models/` e `logs/`; esses artefatos locais não entram no Git.

Após o treino, rode uma mão seeded do MLP contra jogadores aleatórios
(fold/check-call; este smoke não avalia aumentos) e grave o histórico PHH:

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.smoke \
  --model models/imitation-mlp.pkl \
  --players 6 \
  --seed 42
```
