import json

import pytest

from bots.mccfr.abstraction import config
from bots.mccfr.abstraction.config import (
    ABSTRACTION_VERSION,
    STREETS,
    AbstractionVersionError,
    check_version,
    load_abstraction,
)
from bots.mccfr.scripts.count_infosets import BettingRules, count_infosets


def test_loads_all_parameters():
    a = load_abstraction()
    assert a.version == ABSTRACTION_VERSION
    assert a.buckets["preflop"] == 169
    assert set(a.buckets) == set(STREETS) == set(a.bucketing) == set(a.max_raises)
    assert a.actions == ("fold", "check_call", "half_pot", "pot", "all_in")
    assert (a.stack, a.blinds) == (200, (1, 2))


def test_check_version_accepts_configured_version():
    check_version(ABSTRACTION_VERSION)


def test_check_version_reports_both_versions():
    with pytest.raises(AbstractionVersionError) as exc:
        check_version("v0-other")
    assert "v0-other" in str(exc.value) and ABSTRACTION_VERSION in str(exc.value)


def test_version_must_match_parameters(tmp_path):
    raw = json.loads(config.DEFAULT_PATH.read_text())
    raw["buckets"]["river"] = 15
    path = tmp_path / "abstraction.json"
    path.write_text(json.dumps(raw))
    with pytest.raises(AbstractionVersionError, match="does not match"):
        load_abstraction(path)


def test_frozen_total_is_within_ceiling_and_matches_recount():
    a = load_abstraction()
    rules = BettingRules(
        stack=a.stack,
        small_blind=a.blinds[0],
        big_blind=a.blinds[1],
        max_raises=tuple(a.max_raises[s] for s in STREETS),
    )
    recount = count_infosets(tuple(a.buckets[s] for s in STREETS), rules)
    assert a.infosets_total == recount["infosets_total"]
    assert a.infosets_total <= a.infoset_ceiling == 10**6
