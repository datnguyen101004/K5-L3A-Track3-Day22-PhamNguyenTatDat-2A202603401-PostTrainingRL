"""Hand-calculated tests for Bonus S4 objective variants."""

import pytest

from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_loss,
    sequence_clipped_loss,
    sequence_importance_ratio,
)


def test_dr_grpo_advantages_hand_calc():
    # mean([1, 0, 0, 1]) = 0.5 -> unscaled advantages [0.5, -0.5, -0.5, 0.5]
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], group_size=4) == pytest.approx(
        [0.5, -0.5, -0.5, 0.5]
    )
    # Zero-std group remains exact 0.0 without eps/std division
    assert dr_grpo_advantages([1.0, 1.0, 1.0, 1.0], group_size=4) == [0.0, 0.0, 0.0, 0.0]


def test_dr_grpo_loss_hand_calc():
    # Sum of kept token losses = -1 + (1 + 1 + 1) = 2.0; denominator = B * max_len = 2 * 4 = 8 -> 0.25
    per_token = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert dr_grpo_loss(per_token, mask, max_len=4) == pytest.approx(0.25)

    # Masked-out tokens must not affect numerator
    assert dr_grpo_loss([[-1.0, 99.0], [1.0, 1.0, 1.0]], [[1, 0], [1, 1, 1]], max_len=4) == pytest.approx(0.25)


def test_sequence_importance_sampling_hand_calc():
    # Kept tokens: 0.8 and 1.25 -> geometric mean = sqrt(0.8 * 1.25) = 1.0
    assert sequence_importance_ratio([0.8, 1.25, 99.0], [1, 1, 0]) == pytest.approx(1.0)

    # Sequence 1: kept [1.44, 1.0] -> seq_ratio = sqrt(1.44) = 1.2, adv = +1.0 -> -min(1.2, 1.2) = -1.2
    # Sequence 2: kept [1.69, 1.0] -> seq_ratio = sqrt(1.69) = 1.3, clipped at 1.28, adv = +1.0 -> -1.28
    # Batch mean = (-1.2 + -1.28) / 2 = -1.24
    loss = sequence_clipped_loss(
        [[1.44, 1.0], [1.69, 1.0, 5.0]],
        [[1, 1], [1, 1, 0]],
        [1.0, 1.0],
        eps_low=0.2,
        eps_high=0.28,
    )
    assert loss == pytest.approx(-1.24)
