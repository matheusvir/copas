"""Assemble the issue #6 sizing report from the measurement artifacts.

Reads artifacts/small_games/*.csv and artifacts/sizing/*.json and writes
artifacts/sizing/report.md (in Portuguese, like the project's docs).

Example:
    python -m bots.mccfr.scripts.sizing_report
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from bots.mccfr.abstraction.config import ABSTRACTION_VERSION, STREETS, load_abstraction
from bots.mccfr.runinfo import ARTIFACTS_DIR
from bots.mccfr.scripts.small_games import default_out, read_csv

SIZING = ARTIFACTS_DIR / "sizing"
UNCAPPED_COMPAT = SIZING / "infosets_uncapped_openspiel_compat.json"
REDUCTION_VARIANTS = (
    ("PLAN (v1)", "169-100-50-30_r2-2-2-2"),
    ("1. river 30→15", "169-100-50-15_r2-2-2-2"),
    ("2. turn 50→25", "169-100-25-15_r2-2-2-2"),
    ("3. flop 100→50", "169-50-25-15_r2-2-2-2"),
    ("4. 1 raise no river", "169-50-25-15_r2-2-2-1"),
    ("sem teto de raises", "169-100-50-30_rx-x-x-x"),
)
REPRODUCE_SCRIPT = Path(__file__).with_name("reproduce_sizing.sh")


def iteration_estimate(traversal_ms: float, bucketing_ms: float, capped_nodes: int,
                       uncapped_nodes: int) -> dict[str, float]:
    """Raw (OpenSpiel, no raise cap) and scaled (by decision-node ratio) time per iteration."""
    ratio = capped_nodes / uncapped_nodes
    raw_total = traversal_ms + bucketing_ms
    scaled_traversal = traversal_ms * ratio
    scaled_total = scaled_traversal + bucketing_ms
    return {
        "node_ratio": ratio,
        "raw_total_ms": raw_total,
        "scaled_traversal_ms": scaled_traversal,
        "scaled_total_ms": scaled_total,
        "raw_iters_per_hour": 3.6e6 / raw_total,
        "scaled_iters_per_hour": 3.6e6 / scaled_total,
    }


def _load(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run the command that produces it (see --help)")
    return json.loads(path.read_text())


def _fmt(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}g}".replace(".", ",")


def _int(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _small_game_rows(artifacts: Path) -> list[str]:
    rows = []
    runs = [("kuhn", "cfr", 0), ("kuhn", "dcfr", 0), ("kuhn", "es_mccfr", 0),
            ("leduc", "dcfr", 0), ("leduc", "es_mccfr", 0), ("leduc", "es_mccfr", 1),
            ("leduc", "es_mccfr", 2)]
    for game, solver, seed in runs:
        path = artifacts / "small_games" / default_out(game, solver, seed).name
        meta, cps = read_csv(path)
        last = cps[-1]
        seed_txt = "—" if solver == "dcfr" else str(seed)
        rows.append(f"| {game} | {solver} | {seed_txt} | {_int(last.iteration)} | "
                    f"{_fmt(last.elapsed_s)} s | {_fmt(last.nash_conv)} | {_fmt(last.nash_conv / 2)} |")
    return rows


def render(artifacts: Path = ARTIFACTS_DIR) -> str:
    sizing = artifacts / "sizing"
    abstraction = load_abstraction()
    target = _load(sizing / "leduc_target.json")
    official = _load(sizing / "infosets_169-100-50-30_r2-2-2-2_s200.json")
    uncapped = _load(sizing / UNCAPPED_COMPAT.name)
    timing = _load(sizing / "time_per_iter.json")
    bucket = _load(sizing / "bucket_cost.json")
    mem = _load(sizing / "memory.json")
    est = iteration_estimate(timing["mean_ms"], bucket["per_iteration_ms"],
                             official["decision_nodes_total"], uncapped["decision_nodes_total"])
    env = timing["env"]

    lines = [
        "## Dimensionamento do MCCFR heads-up (#6)",
        "",
        f"Abstração congelada: **`{ABSTRACTION_VERSION}`** "
        f"(`bots/mccfr/abstraction/abstraction_v1.json`).",
        "",
        f"Ambiente: open_spiel {env['open_spiel']}, eval7 {env['eval7']}, Python {env['python']}, "
        f"commit `{env['commit']}`, CPU {env['cpu']}.",
        "",
        "### 1. Kuhn e Leduc (exploitability)",
        "",
        "NashConv é a soma dos ganhos de best response; exploitability = NashConv / 2 "
        "(convenção do `pyspiel.exploitability`).",
        "",
        "| Jogo | Solver | Seed | Iterações | Tempo | NashConv | Exploitability |",
        "|---|---|---|---|---|---|---|",
        *_small_game_rows(artifacts),
        "",
        f"**Alvo de exploitability no Leduc: NashConv ≤ {_fmt(target['target'])}** "
        f"(exploitability ≤ {_fmt(target['target'] / 2)}).",
        f"Regra: {target['rule']}.",
        "",
        "### 2. Infosets do heads-up abstrato",
        "",
        "Imperfect recall: infoset = (jogador, street, bucket da street, histórico de apostas). "
        "Grade fchpa, stack 200, blinds 1/2.",
        "",
        "| Street | Nós de decisão | Buckets | Infosets |",
        "|---|---|---|---|",
    ]
    for s in STREETS:
        lines.append(f"| {s} | {_int(official['decision_nodes'][s])} | {official['buckets'][s]} | "
                     f"{_int(official['infosets'][s])} |")
    lines += [
        f"| **total** | {_int(official['decision_nodes_total'])} | | "
        f"**{_int(official['infosets_total'])}** |",
        "",
        "Variantes da ordem de redução (para referência; o gate não precisou de nenhuma):",
        "",
        "| Variante | Infosets | Dentro de 10^6 |",
        "|---|---|---|",
    ]
    for name, tag in REDUCTION_VARIANTS:
        v = _load(sizing / f"infosets_{tag}_s200.json")
        lines.append(f"| {name} | {_int(v['infosets_total'])} | {'sim' if v['within_ceiling'] else 'não'} |")
    lines += [
        "",
        "### 3. Tempo por iteração (ES-MCCFR)",
        "",
        f"- Travessia, `pyspiel.ExternalSamplingMCCFRSolver` no HUNL fchpa do OpenSpiel "
        f"(sem teto de raises, cartas exatas), {_int(timing['iters'])} iterações após "
        f"{_int(timing['warmup'])} de aquecimento, seed {timing['seed']}: média "
        f"{_fmt(timing['mean_ms'])} ms, p50 {_fmt(timing['p50_ms'])} ms, p95 {_fmt(timing['p95_ms'])} ms.",
        f"- Bucketing com eval7, E[HS] contra mão aleatória ({bucket['method']['flop']} no flop e no turn, "
        f"exato no river): flop {_fmt(bucket['per_street']['flop']['mean_ms'])} ms, turn "
        f"{_fmt(bucket['per_street']['turn']['mean_ms'])} ms, river "
        f"{_fmt(bucket['per_street']['river']['mean_ms'])} ms; "
        f"{bucket['evals_per_iteration']} avaliações por iteração = {_fmt(bucket['per_iteration_ms'])} ms.",
        "",
        "| | Travessia | Bucketing | Total por iteração | Iterações por hora |",
        "|---|---|---|---|---|",
        f"| Bruto (limite superior) | {_fmt(timing['mean_ms'])} ms | {_fmt(bucket['per_iteration_ms'])} ms | "
        f"{_fmt(est['raw_total_ms'])} ms | {_int(round(est['raw_iters_per_hour']))} |",
        f"| Escalado pela razão de nós ({_fmt(est['node_ratio'])}) | {_fmt(est['scaled_traversal_ms'])} ms | "
        f"{_fmt(bucket['per_iteration_ms'])} ms | {_fmt(est['scaled_total_ms'])} ms | "
        f"{_int(round(est['scaled_iters_per_hour']))} |",
        "",
        f"Razão de nós = {_int(official['decision_nodes_total'])} nós com teto de 2 raises / "
        f"{_int(uncapped['decision_nodes_total'])} nós da árvore fchpa do OpenSpiel sem teto.",
        "O bucketing calculado na hora domina o custo da iteração, o que favorece tabelas "
        "pré-calculadas na #11.",
        "",
        "### 4. Memória",
        "",
        f"- Blueprint (estratégia média float32 + chave int64): `{mem['blueprint_formula']}` = "
        f"**{_fmt(mem['blueprint_mb'])} MB**.",
        f"- Treino com o ES-MCCFR C++ do OpenSpiel: "
        f"{_fmt(mem['openspiel_measurement']['bytes_per_infostate'])} B por infostate "
        f"(método: {mem['openspiel_measurement']['method']}, "
        f"{_int(mem['openspiel_measurement']['infostates_stored'])} infostates após "
        f"{_int(mem['openspiel_measurement']['iters'])} iterações; limite analítico "
        f"{_fmt(mem['openspiel_measurement']['upper_bound_bytes_per_infostate'])} B) → "
        f"**{_fmt(mem['training_mb'])} MB**.",
        "",
        "### 5. Gate de congelamento",
        "",
        f"{_int(abstraction.infosets_total)} infosets ≤ {_int(abstraction.infoset_ceiling)}: "
        f"a abstração do PLAN 3.5 (169/100/50/30, máx. 2 raises por street) fica congelada como "
        f"`{abstraction.version}`, sem redução.",
        "",
        "### Comandos",
        "",
        "```bash",
        "bash bots/mccfr/scripts/reproduce_sizing.sh",
        "",
        "# conteúdo do script:",
        *[line for line in REPRODUCE_SCRIPT.read_text().splitlines() if line and not line.startswith(("#", "set "))],
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Render the #6 sizing report from artifacts/")
    parser.add_argument("--out", type=Path, default=SIZING / "report.md")
    args = parser.parse_args(argv)
    report = render()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report)
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
