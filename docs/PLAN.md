# COPAS (COmpetitive Poker Agent System)

Comparativo de múltiplos algoritmos para jogar Poker

## 1. Equipe

- Matheus Virgolino Abilio da Silva - 124210975
- Joao Pereira de Oliveira - 124212155
- Lucas Gabriel Moizinho da Silva - 124210955
- Manoel da Nobrega Eustaquio Netto - 124211650
- Railton dos Santos Dantas - 124210969

## 2. Motivação e objetivos

Poker é um teste clássico para decisão com informação incompleta. As cartas do adversário ficam escondidas, a aposta comunica força e o mesmo jogo muda com o número de jogadores na mesa. A literatura registra marcos nesse teste, como o Pluribus em 6-max No-Limit.

O projeto tem dois objetivos. O primeiro é científico: comparar quatro arquiteturas no mesmo jogo e medir qual escala melhor quando a mesa vai de 2 a 6. O segundo é o sistema: entregar uma mesa jogável em que uma pessoa enfrenta os bots pelo navegador.

Decisão de jogo: Texas Hold'em No Limit com ações discretas, de 2 a 6 jogadores na mesma política. Stack inicial de 100 big blinds, blinds 1 e 2. Em cada decisão o jogador escolhe entre fold, check ou call, aumento de meio pote, aumento de pote e all-in. A grade com 5 opções segue o ambiente no-limit do PettingZoo. Ela deixa o treino viável com N variável e a demo próxima do jogo que o grupo já conhece.

Infraestrutura: cada membro utiliza máquina própria, Kaggle e Colab, com algumas horas de GPU disponíveis para os treinos mais pesados. Os orçamentos de simulação e treino foram dimensionados para caber nesse regime.

Vamos reutilizar o que já existe e escrever só o que falta. Motor de regras com [PokerKit](https://github.com/uoftcprg/pokerkit), treino com [OpenSpiel](https://github.com/google-deepmind/open_spiel) e PettingZoo com [RLCard](https://github.com/datamllab/rlcard) como referência, históricos em formato PHH e front React existente como ponto de partida.

## 3. Metodologia

### 3.1 Regra do jogo e motor

A regra oficial no backend é o [PokerKit](https://github.com/uoftcprg/pokerkit). Ele distribui cartas, cobra blinds, valida ações, resolve potes laterais e showdown.

O backend guarda o estado completo e envia para cada cliente só a própria mão mais as cartas abertas. Toda decisão recebe estado padronizado e máscara de ações legais. Todos os bots implementam a mesma interface de decisão: recebem estado e máscara e devolvem ação e motivo curto com equity e pot odds. Essa interface é definida na primeira quinzena e respeitada por todas as trilhas. O PokerKit é usado na demo e no backend; o treino ocorre nos ambientes próprios de cada algoritmo. Os logs de mão são gravados em formato PHH desde o início.

A força da mão e a equity usam [eval7](https://github.com/julianandrews/pyeval7), com núcleo em Cython para rodar dentro do laço de simulação. Ele recebe até 7 cartas e devolve valor comparável, além de traduzir para o nome da jogada e estimar equity por Monte Carlo. O [Treys](https://github.com/ihendley/treys) é mantido como alternativa leve.

Potes laterais em 6-max são validados até a terceira quinzena.

#### 3.1.1 BotAPI v0 (provisória)

A BotAPI v0 é a primeira definição da interface comum. É provisória e
exercitada funcionalmente em heads-up (N=2); o contrato valida N de 2 a 6. A
definição está implementada em `bots/common/api.py` com testes de sucesso e de
erro.

`Observation` é um `dataclass` imutável com:

- `seat`, `n_players` (2 a 6), `n_opponents` (não desistiram; all-in conta);
- `own_cards` (2 cartas) e `board` (0, 3, 4 ou 5 cartas);
- `street` (`preflop`, `flop`, `turn` ou `river`);
- `pot` (fichas no meio, incluindo as apostas da rua), `to_call`;
- `stacks` (uma pilha por assento, fichas atrás; a própria é `stacks[seat]`);
- `button_seat` e `position = (seat − button_seat) mod n_players` (sentido
  horário a partir do botão);
- `legal_actions` (`frozenset` das ações legais).

Não há `history` nem "aposta corrente da rua": as duas ficam registradas como
pendência para as outras trilhas e para o config v2. O assento nunca recebe
cartas de outro assento nem o baralho.

**Invariantes** validadas no construtor: board coerente com `street`; cartas
próprias válidas e fora do board; `n_opponents ≥ 1`; `FOLD` na máscara só se
`to_call > 0`; `CHECK_CALL` sempre presente; máscara não vazia.

`Action` é um `str enum` com cinco valores: `fold`, `check_call` (= "check ou
call", nome congelado em `abstraction_v1.json`), `half_pot`, `pot` e `all_in`.

`Decision` carrega `action`, `reason` (sempre preenchido), `equity` e
`pot_odds`. Os dois últimos são opcionais: o heurístico no pré-flop devolve
`equity=None` e `pot_odds=None` com motivo começando em `chen=`; o aleatório
devolve ambos nulos com motivo `uniform random`. A opcionalidade é justificada
porque Chen e um bot sem avaliação não produzem equity, e inventar o número
violaria o contrato de dados.

**Erros:** `ValueError` para observação ou configuração inválida e
`IllegalActionError` para ação fora da máscara.

**Sizing:** `max_spent = max(contribuição total na mão)`, `pot_after_call =
pot + to_call`, alvo cumulativo `max_spent + fração × pot_after_call` (0,5 ou
1,0). Em heads-up o sizing reduz a `2×top` e `3×top`. O adaptador converte para
a rua: `alvo_da_rua = alvo_cumulativo − (contribuído − aposta_da_rua)`; colapsa
em `all_in` se o alvo alcança o stack inicial; respeita mínimo e máximo; se o
alvo não for aumento legal, cai para `check_call`.

**Pote:** inclui as apostas da rua; `pot_odds = to_call / (pot + to_call)`.
Casos numéricos: blinds 1/2; SB paga 1, BB check, pote 4; SB aposta 2 no flop,
pote 6, `to_call=2`, pot odds `2/(6+2)=0,25`; pote 20 com aposta 10 já contida,
`to_call=10`, pot odds `10/(20+10)=1/3`; `to_call=0` dá pot odds 0. No sizing
heads-up pré-flop, com SB agindo: `max_spent=2`, `to_call=1`, `pot=3`,
`pot_after_call=4`, alvo de meio pote 4 e de pote 6. No flop, com contribuições
2/2 e SB apostando 2: `max_spent=4`, `pot=6`, `to_call=2`, `pot_after_call=8`,
alvo de meio pote `4 + 0,5×8 = 8` e alvo de rua do BB `8 − 2 = 6`.

### 3.2 Bot heurístico

O heurístico parte da [fórmula de Chen](https://www.thepokerbank.com/strategy/basic/starting-hand-selection/chen-formula/) no pré-flop. Ela pontua a carta mais alta, dobra o valor em caso de par, soma por naipe igual e desconta por distância entre as cartas. O contexto de mãos iniciais aparece também no verbete de [mãos iniciais de Texas Hold'em](https://en.wikipedia.org/wiki/Texas_hold_%27em_starting_hands).

No pós-flop o bot estima equity por Monte Carlo contra N menos 1 intervalos e aplica pot odds. A conta base é `valor a pagar / (pote + valor a pagar)`. Se a equity fica abaixo da conta, ele desiste. Pouco acima, ele paga. Bem acima, ele aumenta. Um ajuste bayesiano simples atualiza o peso das mãos do adversário a cada ação. O Monte Carlo opera com orçamento fixo, na ordem de centenas de simulações por decisão, para manter a decisão na ordem de milissegundos.

Os limiares passam por algoritmo genético contra os outros bots. Cada indivíduo reúne limiar de call, limiar de raise, tamanho de aposta e frequência de blefe. A aptidão é o lucro médio em partidas simuladas, com calibração separada por N. Esse bot roda em milissegundos e serve de base para a comparação.

Na v0 desta entrega o bot heurístico é exercitado em heads-up **sem** o ajuste
bayesiano e **sem** o algoritmo genético: o pré-flop usa Chen e o pós-flop usa
Monte Carlo com os limiares provisórios versionados em
`bots/heuristic/config/v1.json`.

### 3.3 Bot por imitação

A imitação aprende jogada humana a partir do [PHH dataset](https://github.com/uoftcprg/phh-dataset), que inclui as 10 mil mãos do Pluribus, com especificação em [PHH spec](https://phh.readthedocs.io) e cópia em [Zenodo](https://zenodo.org/records/17136841). O recorte é de 15 a 20 mil ações com 2, 3 e 6 jogadores.

A entrada reúne cartas próprias, mesa, potes, stacks, posição, N e histórico recente de ações. A saída prevê a ação entre as 5 opções. A arquitetura é um MLP pequeno. Ele joga de forma humana em situação comum e falha fora da distribuição e contra blefe frequente. Esse limite interessa ao relatório.

O sizing contínuo do PHH é mapeado para as 5 ações por fração do pote, com regra fixa e reprodutível: check/call, até 0.4 do pote como meio pote, até 0.8 como pote, acima como all-in, com fallback para check/call. O dataset é balanceado por street e N, com split de treino e validação, e o acompanhamento reporta perda e acurácia por street.

### 3.4 Bot DQN em self-play

O DQN aprende por tentativa e erro em partidas simuladas. O ambiente principal é o [Texas Hold'em No Limit do PettingZoo](https://pettingzoo.farama.org/environments/classic/texas_holdem_no_limit/), que fornece a grade de 5 ações e a máscara de ações legais. [RLCard](https://rlcard.org) e a versão limit ([Texas Holdem do PettingZoo](https://pettingzoo.farama.org/environments/classic/texas_holdem/)) servem como referência de API.

A observação tem tamanho fixo para 6 assentos com preenchimento dos lugares vazios: cartas próprias, mesa, potes e stacks normalizados, posição em relação ao botão, N e janela curta das últimas ações. O treino sorteia N por episódio. Começa com 2, depois inclui 3 e 6, avançando de estágio por critério de winrate contra aleatório e heurístico. A política é compartilhada entre assentos, então o mesmo peso joga em qualquer N. A recompensa é o lucro em big blinds ao fim da mão. O pool de oponentes inclui cópias antigas e o heurístico para evitar overfitting a um estilo só.

### 3.5 Bot MCCFR com amostragem externa

O CFR parte do artigo de [Zinkevich e colegas](https://proceedings.neurips.cc/paper/2007/hash/08d98638c6fcd194a4b1e6992063e944-Abstract.html). Ele acumula arrependimento contrafactual por infoset e converge para equilíbrio em heads-up de soma zero. A tabela pura estoura em Hold'em 6-max, então usamos amostragem externa, que visita só parte da árvore por iteração e viabiliza o treino com abstração.

A abstração segue a prática da área com orçamento explícito: pré-flop com 169 classes sem perda, pós-flop por faixas de força esperada com percentis na ordem de 100 buckets no flop, 50 no turn e 30 no river, com meta de até 10^6 infosets. Ações restritas a fold, check ou call, meio pote, pote e all-in, com no máximo 2 raises por street e aposta acima do pote colapsada em all-in. O alvo principal é heads-up; para 3 e 6 jogadores usamos abstração mais agressiva com fallback heurístico por projeto. O treino roda em [OpenSpiel](https://github.com/google-deepmind/open_spiel), com preferência pelos solvers CFR/MCCFR em C++ com serialização exposta em Python e DCFR como variante padrão; implementação Python pura só como referência. Referência de escala e de deep CFR aparece nos [slides do ICML](https://icml.cc/media/icml-2019/Slides/4443.pdf) e no artigo do [Pluribus na Science](https://www.science.org/doi/10.1126/science.aao1733).

A primeira quinzena dimensiona o problema e congela a abstração somente com medidas anexadas: número de infosets, tempo por iteração e memória do blueprint. O resultado é um blueprint offline com estratégia média, com alvo principal em heads-up. Na demo ele carrega pelo nome e responde por consulta. Situações fora da abstração usam fallback em cascata e determinístico: colapso da sequência para o nó abstraído mais profundo, depois nearest-bucket por equity com cache, e por fim o heurístico calibrado por N; toda ativação é registrada para medir taxa de fallback por N. Em Kuhn e Leduc medimos exploitability. Em Hold'em 6-max medimos lucro contra os outros bots, sem meta de força.

### 3.6 Backend e front interativo

O backend usa FastAPI com [websockets](https://fastapi.tiangolo.com/advanced/websockets/). Ele abre a mesa, aplica PokerKit, registra modelos por nome e grava logs de mão para análise. Cada modelo carrega pelo nome, então a demo troca de bot sem reiniciar a mesa. A regra de poker fica só no backend.

O front parte de projeto existente, como [React-Poker](https://github.com/Mikhail-MM/React-Poker) ou Bear HoldEm Frontend, definido a partir da validação do fork mínimo na primeira quinzena com mesa dinâmica de 2 e 6 assentos e mock de websocket. O produto final inclui 6 assentos dinâmicos, seletor de bot, painel com equity e motivo, e modo bot contra bot para demonstração.

### 3.7 Avaliação

Medimos lucro em big blinds por 100 mãos em 2, 3 e 6 jogadores, com mesmas seeds entre bots e intervalo de confiança. O torneio intermediário usa 5 mil mãos por cenário; o torneio final usa 10 mil mãos por cenário. Medimos exploitability só em Kuhn e Leduc para situar o MCCFR, com alvo definido na Q1 a partir dos dados. O CFR em 6-max é avaliado por bb/100 e análise qualitativa de estilo, sem meta de força. Medimos taxa de ativação do fallback por N e tempo médio por decisão no notebook da demo, com teto de 1 ms para o fallback. Olhamos taxa de entrada no flop por posição e distribuição de ações por street. Anotamos notas curtas de quem jogou contra cada bot. Guardamos pesos, logs, seeds, comandos e versão do ambiente para repetir cada número.

## 4. Entrega

- Repositório com motor em PokerKit, API em FastAPI, scripts de treino em OpenSpiel e PettingZoo, e front React ligado por websocket.
- Pesos e tabelas dos quatro bots com script de reprodução e logs de torneio em 2, 3 e 6 jogadores.
- Demonstração com humano contra bot e modo bot contra bot, com seletor de bot e painel de equity.
- Relatório com decisões, implementação, resultados por N e instruções para rodar a demo.

## 5. Atribuições

Cada membro responde por uma trilha de ponta a ponta. Cada trilha só integra após validação local: jogar contra aleatório, respeitar a interface comum, executar o script de reprodução com seed fixa e gerar log em PHH. Depois todos atuam juntos em integração, documentação e demonstração. O código fica no GitHub e as tarefas são divididas em Project e issues, com quadro de tarefas e alinhamentos curtos.

| Membro | Foco |
|---|---|
| Railton Dantas | MCCFR, HU e abstração: bucketing pré-flop em 169 classes, faixas de equity pós-flop e blueprint heads-up em OpenSpiel. |
| Lucas Gabriel | MCCFR 3/6 + front: amostragem externa, controle de variância, blueprint reduzido para 3/6 com fallback em cascata, exportação do blueprint e metade do front (mesa dinâmica e ligação websocket). |
| Matheus Virgolino | DQN + avaliação: self-play com currículo de N em PettingZoo, protocolo de torneio e métricas. |
| Manoel Netto | Imitação + backend: recorte PHH e MLP, mais PokerKit com FastAPI, estado para N variáveis e registro de modelos. |
| João Pereira | Heurístico + front: eval7, Chen, pot odds, Bayes e genético, mais seletor de bot, painel de equity e demo humana. |

Relatório e documentação serão escritos em conjunto.

## 6. Cronograma

Quatro quinzenas de duas semanas. Cada membro entrega um item por quinzena.

### Quinzena 1: Base (30/11/2026 - 12/12/2026)

| Membro | Entregável |
|---|---|
| Railton Dantas | MCCFR: abstração de cartas definida, Kuhn rodando em OpenSpiel e abstração congelada com medidas de infosets, tempo por iteração e memória. |
| Lucas Gabriel | MCCFR + front: amostragem externa roda em Kuhn e Leduc com DCFR, mais esqueleto da mesa dinâmica. |
| Matheus Virgolino | DQN + avaliação: ambiente PettingZoo NL roda, treino contra aleatório inicia e esboço do protocolo de avaliação. |
| Manoel Netto | Imitação + backend: recorte PHH pronto, pipeline do MLP roda e PokerKit abre mesa com estado para N variável. |
| João Pereira | Heurístico + front: eval7 com Chen e pot odds joga contra aleatório, mais fork com mesa mínima em 2 e 6. |

### Quinzena 2: Bots base jogando (14/12/2026 - 03/01/2027) — ritmo reduzido

| Membro | Entregável |
|---|---|
| Railton Dantas | MCCFR: 169 classes pré-flop e faixas por percentil implementadas (100/50/30, máx 2 raises, teto de 10^6 infosets). |
| Lucas Gabriel | MCCFR + front: exploitability em queda em jogo pequeno com solver C++ e ligação front-backend por websocket. |
| Matheus Virgolino | DQN + avaliação: vence aleatório em heads-up, inicia N igual a 3, API registra modelos e grava logs de mão. |
| Manoel Netto | Imitação + backend: MLP com perda e acurácia por street e API registra modelos por nome. |
| João Pereira | Heurístico + front: Bayes simples, primeira versão do genético e seletor de bot no front. |

### Quinzena 3: Demo jogável (04/01/2027 - 16/01/2027)

| Membro | Entregável |
|---|---|
| Railton Dantas | MCCFR: blueprint heads-up pronto e blueprint reduzido para 6-max com fallback integrado. |
| Lucas Gabriel | MCCFR + front: blueprint carregado com fallback em cascata (colapso, nearest-bucket, heurístico) e modo bot contra bot. |
| Matheus Virgolino | DQN + avaliação: pesos para 2, 3 e 6 com pool de oponentes e torneio de 5 mil mãos por cenário. |
| Manoel Netto | Imitação + backend: modelo exportado e potes laterais em 6-max validados. |
| João Pereira | Heurístico + front: limiares calibrados por N e painel de equity; humano joga contra heurístico. |

### Quinzena 4: Avaliação e reprodução (18/01/2027 - 30/01/2027)

| Membro | Entregável |
|---|---|
| Railton Dantas | MCCFR: número final de bb por 100 em 2, 3 e 6. |
| Lucas Gabriel | MCCFR + front: exploitability final em jogo pequeno, texto da parte teórica e demo integrada. |
| Matheus Virgolino | DQN + avaliação: curvas finais, pesos congelados e torneio reprodutível com seeds. |
| Manoel Netto | Imitação + backend: número final de bb por 100 da imitação e backend congelado. |
| João Pereira | Heurístico + front: análise de estilo, demo humana final e consolidação do relatório. |
