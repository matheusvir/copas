import pytest

from copas.backend.tables import create_table


@pytest.mark.parametrize("player_count", range(2, 7))
def test_table_initializes_for_every_supported_player_count(player_count: int) -> None:
    state = create_table(player_count)
    expected_blinds = (2, 1) if player_count == 2 else (1, 2) + (0,) * (player_count - 2)

    assert state.player_count == player_count
    assert tuple(state.starting_stacks) == (200,) * player_count
    assert tuple(state.bets) == expected_blinds
    assert sum(state.starting_stacks) - sum(state.stacks) == 3
    assert state.can_deal_hole()


@pytest.mark.parametrize("player_count", [0, 1, 7])
def test_table_rejects_unsupported_player_count(player_count: int) -> None:
    with pytest.raises(ValueError):
        create_table(player_count)


def test_table_validates_stack_vector_and_ante() -> None:
    with pytest.raises(ValueError):
        create_table(3, starting_stacks=(200, 200))
    with pytest.raises(ValueError):
        create_table(2, starting_stacks=(200, 0))
    with pytest.raises(ValueError):
        create_table(2, ante=-1)
