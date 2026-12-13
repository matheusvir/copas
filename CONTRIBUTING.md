# Contribuindo com o Copas

Fluxo de trabalho do projeto. Vale para as 5 trilhas (`heuristic`, `imitation`, `dqn`, `mccfr`, `infra`) e para a integração da demo.

Inspirado no fluxo do PSoft Arena, adaptado para times sem revisão cruzada especialista: cada dono é responsável pelo próprio bot, com checklist leve no lugar de revisor especialista.

## Idioma

Documentos (`README.md`, `docs/PLAN.md`, esta `CONTRIBUTING.md`) ficam em português. Código, comentários, commits e nomes de branch vão em inglês.

## Antes de começar

1. Clone o repositório:

   ```bash
   git clone https://github.com/matheusvir/copas.git
   cd copas
   ```

2. Use Python 3.12+ e crie o ambiente da sua trilha:

   ```bash
   python -m venv .venv && source .venv/bin/activate
   pip install -r requirements-dev.txt  # quando existir; senão, da sua trilha
   ```

3. Valide o smoke test da sua trilha antes de abrir branch (jogar vs aleatório + script repro com seed fixa + log PHH).

4. Leia, nesta ordem:
   - `README.md`
   - `docs/PLAN.md`: contrato, orientação por bot e cronograma.
   - Issue do seu entregável e da entrega da sua trilha.
   - Esta `CONTRIBUTING.md` para branches, PRs e DoD.

## Branches

- `main`: versão entregue. **Sem commit direto.**
- `feat/<bot>-<slug>-<issue>`: uma branch por issue, criada a partir de `main` atualizada.
  Formato: prefixo `feat/` + trilha + slug curto + número da issue, tudo minúsculo com hífen.
  Exemplos: `feat/heuristic-chen-potodds-12`, `feat/dqn-env-petzoo-7`, `feat/mccfr-blueprint-9`.
  Correções usam `fix/<bot>-<slug>-<issue>`; docs, `docs/<slug>-<issue>`.

  ```bash
  git switch main && git pull --ff-only
  git switch -c feat/dqn-env-petzoo-7
  ```

Sem branch de integração `projeto`: a integração acontece via PRs pequenos direto para `main` e tags por quinzena (`q1`, `q2`, `q3`, `q4`).

## Pull requests

- `feat/*` -> `main`: PR pequeno e focado em 1 issue. Descreva o que muda e por que, linke a issue (`closes #N`), diga como testar e mostre evidência (log, curva, comando repro).
- **Sem squash.** Mantenha os commits da branch; o merge commit preserva o histórico.
- **Self-merge liberado após checklist.** O autor pode mergear o próprio PR desde que o checklist esteja verde. Se houver alguém disponível, peça um review leve de checklist (não exige ser especialista no bot).
- Se a branch ficou para trás, faça rebase em `main` (não merge de `main` na branch):

  ```bash
  git fetch origin
  git rebase origin/main
  ```

### Título do PR

Mesmo padrão dos commits: `<tipo>(<escopo>): <descrição curta em inglês>`.

```text
feat(heuristic): Chen preflop and pot-odds postflop bot vs random
```

Vale `feat`, `fix`, `test`, `refactor`, `docs`, `build` e `chore`, com o escopo da trilha. Sem `Feat/` com maiúscula nem número da issue solto no título (a issue vai em `closes #N` no corpo).

### Template de PR

```markdown
## O que muda e por quê

## Issue que fecha
closes #

## Como testar
comandos + seed

## Evidência
logs / curvas / screenshots

## Checklist
- [ ] joga vs aleatório
- [ ] respeita BotAPI (estado + máscara -> ação + motivo)
- [ ] script repro roda com seed fixa
- [ ] log PHH gerado
- [ ] sem debug, TODO solto ou artefato gerado
```

## Revisores por trilha

Review leve de checklist, sem exigir especialidade no bot. O revisor está registrado no corpo da issue. Self-merge continua liberado após o checklist.

| Trilha | Dono | Revisor |
|---|---|---|
| Heurístico + front | @jpereira-Dev | @ManoelNetto26 |
| Imitação + backend | @ManoelNetto26 | @matheusvir |
| DQN + avaliação | @matheusvir | @jpereira-Dev |
| MCCFR parte 1 | @RailtonDantas | @Lucaslg7 |
| MCCFR parte 2 + front | @Lucaslg7 | @RailtonDantas |

## Commits

Use [Conventional Commits](https://www.conventionalcommits.org/), escopo = trilha/recurso:

```text
feat(heuristic): add pot odds to postflop decision
fix(dqn): mask illegal actions
test(imitation): cover per-street accuracy
docs(plan): clarify blueprint fallback
```

- Tipos: `feat`, `fix`, `test`, `refactor`, `docs`, `build`, `chore`.
- Escopo em minúsculo, igual à trilha (`heuristic`, `imitation`, `dqn`, `mccfr`, `backend`, `frontend`, `infra`, `docs`).
- Mensagem em inglês, no imperativo e sem `wip`/`fixes` genéricos.

## Mudança de contrato

Alteração na BotAPI (formato de estado, máscara, ação, motivo com equity/pot odds) ou no formato de log PHH exige, **no mesmo PR**:

1. `docs/PLAN.md` atualizado no trecho de contrato.
2. Teste cobrindo o novo comportamento (sucesso + erro).
3. Justificativa explícita no PR.

PR sem os itens aplicáveis não mergeia. Contrato fixado (5 ações, N 2–6, 100bb blinds 1/2, BotAPI, PHH, métricas bb/100) só muda com justificativa explícita.

## Planejamento e revisão de qualidade

- Antes de implementar, defina um plano curto na issue: escopo, fora de escopo e critério de aceite.
- Em toda implementação, revise o diff para code smells: duplicação evitável, nomes pouco claros, responsabilidades misturadas, métodos extensos.
- Mantenha treinos e avaliações reprodutíveis: seeds, comandos e versão do ambiente no log/PR.

## Definição de pronto

Um PR só é mergeável quando:

- Smoke da trilha verde (vs aleatório + repro com seed + PHH).
- Respeita a BotAPI e não quebra as outras trilhas.
- Contrato/doc atualizados quando aplicável.
- Checklist do PR marcado.
- Sem código de debug, `TODO` solto ou arquivo gerado commitado.
- Issue movida para Done no Project.

## Project e labels

- Project `copas`: colunas `Backlog, To Do, In Progress, Review, Done`. Views por bot + tabela por quinzena.
- Labels por trilha: `bot/heuristic`, `bot/imitation`, `bot/dqn`, `bot/mccfr`, `infra`.
- Tipo: `type:feat`, `type:fix`, `type:docs`, `type:chore`, `type:test`.
- Tamanho: `size: S`, `size: M`, `size: L`. Sprint: `sprint:q1`, `sprint:q2`, `sprint:q3`, `sprint:q4`.
