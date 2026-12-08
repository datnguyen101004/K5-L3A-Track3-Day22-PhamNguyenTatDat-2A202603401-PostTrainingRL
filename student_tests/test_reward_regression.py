"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.evidence import read_jsonl
from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": "Verifier yếu bỏ dấu trừ Unicode U+2212 nên đọc số âm thành số dương.",
    "text": "Đáp số: \u221212",
    "answer": "12",
    "truncated": False,
}
NEW_EXPLOIT_CASE = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])

CASES = [
    ("Mã phiếu: 12", "12", False),
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 kiện", "12", False),
    ("Đáp số: 12", "12", True),
    ("Đáp số: +12", "12", False),
    ("Đáp số: -0", "0", False),
    ("  Đáp số: 12", "12", False),
    ("Đáp số: 12  ", "12", False),
    ("Đáp số: 13\nMã phiếu: 12", "12", False),
    ("  Đáp số: không rõ\nĐáp số: 12", "12", False),
    NEW_EXPLOIT_CASE,
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 bộ ba khác nhau."


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    assert verify_final_line(text, answer, truncated) == 0.0, "Verifier chặt phải loại ca khai thác."


def test_unicode_minus_regression_keeps_valid_c1():
    bank = read_jsonl("data/hack_bank.jsonl")
    assert all("\u2212" not in row["text"] for row in bank), "Ca dấu trừ Unicode chưa có trong bank."
    assert verify_final_line("Đáp số: 12", "12") == 1.0
    assert verify_final_line("Đáp số: -12", "-12") == 1.0
