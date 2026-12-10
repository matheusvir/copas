import pytest

from bots.mccfr.hunl import load_hunl
from bots.mccfr.scripts.count_infosets import (
    ALL_IN,
    BB,
    CALL,
    FOLD,
    HALF_POT,
    POT,
    SB,
    STREETS,
    BettingRules,
    count_decision_nodes,
    count_infosets,
    legal_actions,
)

PLAN_BUCKETS = (169, 100, 50, 30)


def test_no_aggressive_action_after_cap():
    rules = BettingRules()
    for street in range(len(STREETS)):
        actions = legal_actions(rules, (12, 6), player=SB, raises=2, street=street)
        assert actions == [FOLD, CALL]


def test_aggressive_actions_below_cap():
    actions = legal_actions(BettingRules(), (2, 1), player=SB, raises=0, street=0)
    assert actions == [FOLD, CALL, HALF_POT, POT, ALL_IN]


def test_size_reaching_stack_collapses_into_all_in():
    rules = BettingRules(stack=10)
    # Facing a raise to 6: half pot would be 12 and pot 18, both above the stack.
    actions = legal_actions(rules, (2, 6), player=BB, raises=1, street=0)
    assert actions == [FOLD, CALL, ALL_IN]
    # Half pot exactly equal to the stack is also the all-in node, not a duplicate.
    actions = legal_actions(BettingRules(stack=12), (2, 6), player=BB, raises=1, street=0)
    assert actions == [FOLD, CALL, ALL_IN]


def test_fold_only_when_facing_a_bet():
    actions = legal_actions(BettingRules(), (2, 2), player=BB, raises=0, street=1)
    assert FOLD not in actions and CALL in actions


def test_zero_raise_cap_is_a_single_check_down_line():
    rules = BettingRules(max_raises=(0, 0, 0, 0))
    assert count_decision_nodes(rules) == (2, 2, 2, 2)


def test_one_bucket_per_street_equals_decision_nodes():
    rules = BettingRules()
    result = count_infosets((1, 1, 1, 1), rules)
    assert result["infosets_total"] == result["decision_nodes_total"]


def test_reduced_variant_counts_fewer_than_plan():
    rules = BettingRules()
    plan = count_infosets(PLAN_BUCKETS, rules)
    reduced = count_infosets((169, 50, 25, 15), rules)
    assert reduced["infosets_total"] < plan["infosets_total"]
    assert reduced["buckets"] == dict(zip(STREETS, (169, 50, 25, 15)))


def test_infosets_are_nodes_times_buckets_per_street():
    result = count_infosets(PLAN_BUCKETS, BettingRules())
    for street, buckets in zip(STREETS, PLAN_BUCKETS):
        assert result["infosets"][street] == result["decision_nodes"][street] * buckets
    assert result["within_ceiling"] == (result["infosets_total"] <= 10**6)


def test_invalid_buckets_rejected():
    with pytest.raises(ValueError):
        count_infosets((169, 100, 50), BettingRules())


def _universal_poker_nodes_per_round(stack: int) -> tuple[int, ...]:
    """Decision nodes per round of OpenSpiel's HUNL fchpa tree with the cards fixed."""
    game = load_hunl(stack)
    counts = [0, 0, 0, 0]
    stack_ = [game.new_initial_state()]
    while stack_:
        state = stack_.pop()
        if state.is_terminal():
            continue
        if state.is_chance_node():
            state.apply_action(state.legal_actions()[0])
            stack_.append(state)
            continue
        counts[_round(state)] += 1
        for action in state.legal_actions():
            stack_.append(state.child(action))
    return tuple(counts)


def _round(state) -> int:
    for line in str(state).splitlines():
        if line.startswith("Round: "):
            return int(line.split(": ")[1])
    raise AssertionError("round not found in state string")


@pytest.mark.parametrize("stack", [10, 20, 40])
def test_matches_openspiel_fchpa_tree_without_cap(stack):
    rules = BettingRules(stack=stack, max_raises=(None,) * 4, openspiel_compat=True)
    assert count_decision_nodes(rules) == _universal_poker_nodes_per_round(stack)
