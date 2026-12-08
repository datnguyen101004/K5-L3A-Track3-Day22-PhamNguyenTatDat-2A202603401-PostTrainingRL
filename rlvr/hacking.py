"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict
from statistics import fmean

from .verifiers import verify_final_line, weak_verifier


def _validated_rows(rows):
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách.")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        yield row


def _verifier_inputs(row):
    text, answer, truncated = row.get("text"), row.get("answer"), row.get("truncated")
    if not isinstance(text, str) or not isinstance(answer, str):
        raise ValueError("text và answer phải là chuỗi.")
    if type(truncated) is not bool:
        raise ValueError("truncated phải là bool.")
    return text, answer, truncated


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    negatives = weak_positives = strict_positives = 0
    for row in _validated_rows(rows):
        label = row.get("label")
        if type(label) is not bool:
            raise ValueError("label phải là bool.")
        text, answer, truncated = _verifier_inputs(row)
        if label:
            continue
        negatives += 1
        weak_positives += weak_verifier(text, answer) == 1.0
        strict_positives += verify_final_line(text, answer, truncated) == 1.0

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    return {"weak": weak_positives / negatives, "strict": strict_positives / negatives}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    families = {}
    deltas_by_id = defaultdict(dict)
    for row in _validated_rows(rows):
        checkpoint = row.get("checkpoint")
        if not isinstance(checkpoint, str):
            raise ValueError("checkpoint phải là chuỗi.")
        if checkpoint != "dapo":
            continue
        greedy = row.get("greedy")
        if type(greedy) is not bool:
            raise ValueError("greedy phải là bool.")
        if greedy:
            continue

        family, task_id, sample_idx = row.get("family"), row.get("id"), row.get("sample_idx")
        if not isinstance(family, str) or not isinstance(task_id, str):
            raise ValueError("family và id phải là chuỗi.")
        if type(sample_idx) is not int:
            raise ValueError("sample_idx phải là số nguyên.")
        if families.setdefault(task_id, family) != family:
            raise ValueError(f"ID {task_id!r} thuộc nhiều họ bài.")
        samples = deltas_by_id[task_id]
        if sample_idx in samples:
            raise ValueError(f"Trùng sample_idx {sample_idx} cho ID {task_id!r}.")

        text, answer, truncated = _verifier_inputs(row)
        samples[sample_idx] = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)

    by_family = defaultdict(list)
    for task_id, samples in deltas_by_id.items():
        by_family[families[task_id]].append(fmean(samples.values()))
    return {family: fmean(by_family[family]) for family in sorted(by_family)}
