"""Bonus S4: Policy objective variants (Dr. GRPO and Sequence-level Importance Sampling)."""

from math import exp, isfinite, log
from statistics import mean

from rlvr.objectives import clipped_token_loss


def _validate_finite_list(values: list[float], name: str) -> None:
    if not isinstance(values, list) or not all(
        type(v) is int or (isinstance(v, float) and isfinite(v)) for v in values
    ):
        raise ValueError(f"{name} phải là danh sách số hữu hạn.")


def dr_grpo_advantages(rewards: list[float], group_size: int) -> list[float]:
    """Dr. GRPO unscaled group advantage: A_i = r_i - mean(r_group).

    Loại bỏ chia cho std của nhóm để tránh khuếch đại quá mức các bài quá dễ
    hoặc quá khó (difficulty bias).

    Ví dụ tính tay với rewards=[1.0, 0.0, 0.0, 1.0], group_size=4:
      mean = 0.5 -> advantages = [0.5, -0.5, -0.5, 0.5]
    (khác với GRPO chuẩn chia std mẫu 0.57735 cho +/-0.8660).
    """
    if type(group_size) is not int or group_size < 1:
        raise ValueError("group_size phải là số nguyên dương.")
    _validate_finite_list(rewards, "rewards")
    if len(rewards) % group_size:
        raise ValueError("Độ dài rewards phải chia hết cho group_size.")
    if not rewards:
        return []
    advs: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = rewards[start:start + group_size]
        mu = mean(group)
        advs.extend(r - mu for r in group)
    return advs


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Dr. GRPO loss: sum(masked token losses) / (batch_size * max_len).

    Chuẩn hóa theo hằng số B * L_max thay vì độ dài từng completion (GRPO) hay
    tổng token thực tế (DAPO), giúp loại bỏ length bias cho cả mẫu đúng lẫn sai.

    Ví dụ tính tay với per_token=[[-1.0], [1.0, 1.0, 1.0]], mask=[[1], [1, 1, 1]], max_len=4:
      B = 2, mẫu số = 2 * 4 = 8, tổng loss = -1.0 + 3.0 = 2.0 -> 2.0 / 8 = 0.25.
    """
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải cùng số hàng.")
    if not per_token:
        return 0.0
    total_loss = 0.0
    for losses, flags in zip(per_token, mask, strict=True):
        _validate_finite_list(losses, "per_token row")
        if not isinstance(flags, list) or len(losses) != len(flags) or any(
            type(f) is not int or f not in (0, 1) for f in flags
        ):
            raise ValueError("mask hàng không hợp lệ.")
        total_loss += sum(loss for loss, flag in zip(losses, flags, strict=True) if flag == 1)
    return total_loss / (len(per_token) * max_len)


def sequence_importance_ratio(token_ratios: list[float], mask: list[int]) -> float:
    """Sequence-level geometric-mean importance ratio: (prod_{t: mask_t=1} r_t)^(1 / T).

    Tính trong log-space: exp(mean(log(r_t) for mask_t=1)) để ổn định độ dài
    và tránh bùng nổ tích ratio theo chiều dài chuỗi (GSPO-style).

    Ví dụ tính tay với token_ratios=[0.8, 1.25, 2.0], mask=[1, 1, 0]:
      T = 2 token giữ lại -> (0.8 * 1.25)^(1/2) = 1.0^(0.5) = 1.0.
    """
    _validate_finite_list(token_ratios, "token_ratios")
    if not isinstance(mask, list) or len(token_ratios) != len(mask) or any(
        type(f) is not int or f not in (0, 1) for f in mask
    ):
        raise ValueError("mask không hợp lệ.")
    kept = [r for r, f in zip(token_ratios, mask, strict=True) if f == 1]
    if not kept:
        return 1.0
    if any(r <= 0 for r in kept):
        raise ValueError("token_ratios được giữ phải dương.")
    return exp(mean(log(r) for r in kept))


def sequence_clipped_loss(
    token_ratios: list[list[float]],
    mask: list[list[int]],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float = 0.28,
) -> float:
    """Sequence-level clipped surrogate loss trung bình trên batch các chuỗi.

    Mỗi chuỗi tính một sequence importance ratio s_i rồi clip bằng
    clipped_token_loss(s_i, A_i, eps_low, eps_high).
    """
    _validate_finite_list(advantages, "advantages")
    if len(token_ratios) != len(mask) or len(token_ratios) != len(advantages):
        raise ValueError("Kích thước batch giữa token_ratios, mask, advantages không khớp.")
    if not token_ratios:
        return 0.0
    losses = []
    for ratios, flags, adv in zip(token_ratios, mask, advantages, strict=True):
        seq_ratio = sequence_importance_ratio(ratios, flags)
        losses.append(clipped_token_loss(seq_ratio, adv, eps_low=eps_low, eps_high=eps_high))
    return mean(losses)
