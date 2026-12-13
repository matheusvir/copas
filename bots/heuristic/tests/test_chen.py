"""Chen formula tests: user fixture plus one vector per table step."""
import pytest

from bots.heuristic.chen import chen_score


@pytest.mark.parametrize(
    "cards,expected",
    [
        (("As", "Ah"), 20),  # AA
        (("Ks", "Kh"), 16),  # KK
        (("As", "Ks"), 12),  # AKs
        (("Js", "9s"), 8),  # J9s
        (("7s", "4h"), 2),  # 7s4h
        (("As", "5h"), 5),  # A5o
        (("7s", "2h"), -1),  # 72o
    ],
)
def test_user_fixture(cards, expected):
    assert chen_score(*cards) == expected


@pytest.mark.parametrize(
    "cards,expected",
    [
        (("7s", "7h"), 7),  # 77: pair value, no straight bonus
        (("2s", "2h"), 5),  # 22: pair floor
        (("Js", "Th"), 7),  # JTo: gap-0 bonus
        (("9s", "5s"), 3),  # 9s5s: gap-3 discount
        (("As", "2h"), 5),  # A2o: ace-high, gap 4+
        (("Ks", "Qh"), 8),  # KQo: no bonus because K is not below Q
        (("Qs", "Js"), 9),  # QJs: no bonus because Q is not below Q
        (("As", "Qs"), 11),  # AQs
        (("As", "Js"), 10),  # AJs
        (("Ks", "Qs"), 10),  # KQs
        (("Ts", "Th"), 10),  # TT
    ],
)
def test_step_vectors(cards, expected):
    assert chen_score(*cards) == expected


def test_order_does_not_matter():
    assert chen_score("As", "Ks") == chen_score("Ks", "As")
    assert chen_score("7s", "2h") == chen_score("2h", "7s")


def test_ceil_of_negative_half_point():
    # 7-2 offsuit scores -1.5 before rounding and must round up to -1.
    assert chen_score("7s", "2h") == -1


def test_invalid_card_rejected():
    with pytest.raises(ValueError):
        chen_score("As", "Zz")
    with pytest.raises(ValueError):
        chen_score("A", "Ks")
