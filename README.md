# COPAS (COmpetitive Poker Agent System)

## Bot de imitação

Com o ambiente virtual e o arquivo em `data/raw/poker-hand-histories.zip`, gere
um recorte No-Limit provisório para os grupos disponíveis (2 e 6 jogadores):

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.dataset \
  --source data/raw/poker-hand-histories.zip \
  --path-contains pluribus \
  --path-contains nolimit \
  --players 2 \
  --players 6 \
  --per-stratum 1500 \
  --output data/processed/imitation-nt-2-6.jsonl \
  --seed 42
```

O coletor lê arquivos `.phh` e `.phhs`, aceita apenas a variante `NT` por
padrão e seleciona até 1.500 decisões por combinação de N e street. O corpus
baixado tem fontes suficientes identificadas para 2p No-Limit e 6p Pluribus,
mas as mãos 3p examinadas são Fixed-Limit; elas ficam excluídas para não misturar
regras. PHH com cartas próprias censuradas para o jogador da decisão são
ignorados. A fração de sizing é o total de fichas adicionado dividido pelo pote
anterior à ação.

Treine primeiro o modelo observado 2p/6p que será usado como professor:

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.model \
  --dataset data/processed/imitation-nt-2-6.jsonl \
  --model models/imitation-nt-2-6.pkl \
  --metrics logs/imitation-nt-2-6-metrics.json \
  --seed 42
```

Gere os 6 mil exemplos sintéticos 3p restantes com PokerKit. O MLP observado
2p/6p serve como professor inicial; perfis seeded variam a política. Cada linha
fica marcada como `synthetic_policy_pool`, separada dos PHHs observados. O PHH
gerado, o JSONL e o manifesto registram seed, hashes, balanceamento e auditorias:

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.synthetic \
  --teacher-model models/imitation-nt-2-6.pkl \
  --observed-dataset data/processed/imitation-nt-2-6.jsonl \
  --per-street 1500 \
  --seed 42
```

Para treinar um artefato roteado, que mantém o modelo observado em 2p/6p e usa
um especialista separado apenas em 3p:

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.model \
  --route-observed data/processed/imitation-nt-2-6.jsonl \
  --route-synthetic data/processed/imitation-nt-3-synthetic.jsonl \
  --model models/imitation-nt-2-3-6-routed.pkl \
  --route-candidate-model models/imitation-nt-2-3-6-routed-candidate.pkl \
  --metrics logs/imitation-nt-2-3-6-routed-comparison.json \
  --seed 42
```

O holdout observado confirma probabilidades idênticas do fallback para 2p/6p.
Não há holdout humano 3p: a validação do especialista mede apenas concordância
com a política sintética.

O dataset, o modelo e as métricas são gravados em `data/processed/`,
`models/` e `logs/`; esses artefatos locais não entram no Git.

Rode mãos seeded do modelo roteado contra jogadores aleatórios
(fold/check-call; este smoke não avalia aumentos) e grave o histórico PHH:

```bash
PYTHONPATH=src .venv/bin/python -m copas.imitation.smoke \
  --model models/imitation-nt-2-3-6-routed.pkl \
  --players 3 \
  --seed 42
```
