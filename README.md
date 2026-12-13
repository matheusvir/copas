# COPAS (COmpetitive Poker Agent System)

## Bot heurístico (v0)

Bot de Texas Hold'em No-Limit que decide só com informação pública e as próprias
cartas. No pré-flop usa a
[fórmula de Chen](https://www.thepokerbank.com/strategy/basic/starting-hand-selection/chen-formula/);
do flop em diante estima a equidade por Monte Carlo com
[eval7](https://github.com/quincydoe/eval7) e compara com as pot odds.

### Preparar o ambiente

```bash
python3 -m venv /tmp/copas-venv
source /tmp/copas-venv/bin/activate
pip install -r bots/heuristic/requirements.txt
```

### Testes

```bash
python -m pytest bots/common bots/heuristic -q
```

### Reproduzir um confronto contra o bot aleatório

```bash
python -m bots.heuristic.scripts.repro_vs_random --seed 42 --hands 100 --out artifacts/heuristic/seed42
python -m bots.heuristic.scripts.repro_vs_random --seed 42 --hands 100 --out artifacts/heuristic/seed42_rep
diff -r artifacts/heuristic/seed42 artifacts/heuristic/seed42_rep
```

O comando grava `match.log` (cabeçalho com seed, número de mãos e versões de
Python, PokerKit e eval7, seguido de uma linha por decisão) e um arquivo PHH por
mão. O resumo impresso mostra o saldo de fichas e as vitórias, empates e derrotas
de cada bot. Rodar duas vezes com a mesma seed produz diretórios idênticos byte a
byte. `artifacts/` é ignorado pelo Git.

Cada arquivo PHH carrega de volta com PokerKit e, ao ser re jogado, devolve os
mesmos `payoffs` da partida. O campo opcional `players` registra o bot de cada
assento; `hand` e `winnings` ficam de fora para que o histórico seja derivado só
do estado.

### Limitações desta versão

- Só heads-up (N=2). O contrato da BotAPI aceita de 2 a 6 jogadores, mas o
  runner e a política v0 exercitam apenas dois.
- A detecção de aumento no pré-flop assume heads-up: com `to_call >= 2` houve
  aumento. Em mesas com mais jogadores essa regra não vale.
- No pré-flop a decisão não calcula equidade nem pot odds (`equity` e
  `pot_odds` ficam nulos); o motivo começa com `chen=`.
- Os limiares de `bots/heuristic/config/v1.json` são provisórios e vieram da
  leitura da fonte da fórmula, não de calibração. A calibração genética posterior
  deve substituí-los; os valores e a proveniência estão no próprio JSON.
- A `Observation` ainda não inclui histórico nem a aposta corrente da rua; o bot
  decide apenas com o que está no contrato.
