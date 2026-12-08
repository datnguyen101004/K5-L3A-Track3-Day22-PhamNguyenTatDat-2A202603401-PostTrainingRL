"""Split tasks and calibrate offline group sampling."""

import re
from collections import defaultdict, deque
from statistics import fmean

from rlvr.evidence import json_line
from rlvr.prompting import prompt_hash


_OPERAND = re.compile(r"\s*(-?[0-9]+|\()")
_OPERATOR = re.compile(r"\s*([+*-])")
_CLOSE_PAREN = re.compile(r"\s*\)")
_PRECEDENCE = {"+": 1, "-": 1, "*": 2}
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("Biểu thức phải là chuỗi.")

    def parse(offset, min_precedence=1):
        operand = _OPERAND.match(expr, offset)
        if operand is None:
            raise ValueError(f"Thiếu toán hạng tại vị trí {offset}.")
        token = operand[1]
        offset = operand.end()
        if token == "(":
            left, offset = parse(offset)
            closing = _CLOSE_PAREN.match(expr, offset)
            if closing is None:
                raise ValueError(f"Thiếu ngoặc đóng tại vị trí {offset}.")
            offset = closing.end()
        else:
            left = token.lstrip("-0") or "0"
            if left != "0" and token.startswith("-"):
                left = f"-{left}"

        while operator := _OPERATOR.match(expr, offset):
            symbol = operator[1]
            precedence = _PRECEDENCE[symbol]
            if precedence < min_precedence:
                break
            # Bên phải chỉ lấy phép có độ ưu tiên cao hơn để giữ kết hợp trái.
            right, offset = parse(operator.end(), precedence + 1)
            if symbol in ("+", "*") and left > right:
                left, right = right, left
            left = f"({left}{symbol}{right})"
        return left, offset

    fingerprint, offset = parse(0)
    if expr[offset:].strip():
        raise ValueError(f"Ký tự không hợp lệ tại vị trí {offset}.")
    return fingerprint


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("Dữ liệu bài toán phải là danh sách.")
    if not isinstance(heldout_families, (tuple, list)) or any(
        not isinstance(family, str) or not family for family in heldout_families
    ):
        raise ValueError("Các họ held-out phải là chuỗi khác rỗng.")
    heldout = set(heldout_families)
    tasks = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi bài toán phải là một dict.")
        task_id, family = row.get("id"), row.get("family")
        expr, prompt, split = row.get("expr"), row.get("prompt"), row.get("split")
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise ValueError("ID và họ bài phải là chuỗi khác rỗng.")
        if not isinstance(split, str) or split not in _SPLIT_PRIORITY:
            raise ValueError(f"Split không hợp lệ cho bài {task_id}.")
        if family in heldout:
            split = "heldout"
        elif split == "heldout":
            raise ValueError(f"Họ bài không thuộc held-out: {family}.")
        if not isinstance(expr, str) or not isinstance(prompt, list) or any(
            not isinstance(message, dict)
            or not isinstance(message.get("role"), str)
            or not isinstance(message.get("content"), str)
            for message in prompt
        ):
            raise ValueError(f"Biểu thức hoặc prompt không hợp lệ cho bài {task_id}.")
        try:
            canonical_row = json_line(row)
            digest = prompt_hash(prompt)
        except TypeError as exc:
            raise ValueError(f"Dữ liệu JSON không hợp lệ cho bài {task_id}.") from exc
        sort_key = (task_id, _SPLIT_PRIORITY[split], canonical_row)
        tasks.append((sort_key, split, digest, expr_fingerprint(expr), row))

    splits = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids, seen_prompts, seen_exprs = set(), set(), set()
    for sort_key, split, digest, fingerprint, row in sorted(tasks, key=lambda task: task[0]):
        task_id = sort_key[0]
        if task_id in seen_ids or digest in seen_prompts or fingerprint in seen_exprs:
            continue
        seen_ids.add(task_id)
        seen_prompts.add(digest)
        seen_exprs.add(fingerprint)
        splits[split].append(row)
    return splits


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1].")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    p = float(p)
    return p**G + (1.0 - p)**G


def _index_passrates(passrates):
    if not isinstance(passrates, list):
        raise ValueError("Dữ liệu calibration phải là danh sách.")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng calibration phải là một dict.")
        task_id, family, correct = row.get("id"), row.get("family"), row.get("c")
        if not isinstance(task_id, str) or not task_id or not isinstance(family, str) or not family:
            raise ValueError("ID và họ bài phải là chuỗi khác rỗng.")
        samples = row.get("n", 8)
        if type(correct) is not int or not 0 <= correct <= 8 or type(samples) is not int or samples != 8:
            raise ValueError(f"Số mẫu calibration không hợp lệ cho bài {task_id}.")
        if task_id in by_id:
            raise ValueError(f"ID calibration bị trùng: {task_id}.")
        by_id[task_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if type(n) is not int or n < 0:
        raise ValueError("n phải là số nguyên không âm.")
    if type(lo) is not int or type(hi) is not int or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 ≤ lo ≤ hi ≤ 8, với lo và hi là số nguyên.")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool.")

    by_id = _index_passrates(passrates)
    eligible = sorted(
        (row for row in by_id.values() if lo <= row["c"] <= hi),
        key=lambda row: (abs(row["c"] - 4), row["id"]),
    )
    if len(eligible) < n:
        raise ValueError(f"Chỉ có {len(eligible)} bài đủ điều kiện để chọn {n} bài.")
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    by_family = defaultdict(deque)
    for row in eligible:
        by_family[row["family"]].append(row["id"])

    pending = deque(by_family[family] for family in sorted(by_family))
    selected = []
    while len(selected) < n:
        family_ids = pending.popleft()
        selected.append(family_ids.popleft())
        if family_ids:
            pending.append(family_ids)
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if type(G) is not int or G < 1:
        raise ValueError("G phải là số nguyên dương.")
    if not isinstance(ids, list):
        raise ValueError("ID yêu cầu phải nằm trong một danh sách.")

    by_id = _index_passrates(passrates)
    seen = set()
    predictions = []
    for task_id in ids:
        if not isinstance(task_id, str) or task_id not in by_id:
            raise ValueError(f"ID không có trong calibration: {task_id!r}.")
        if task_id in seen:
            raise ValueError(f"ID yêu cầu bị trùng: {task_id}.")
        seen.add(task_id)
        predictions.append(zero_std_prob(by_id[task_id]["c"] / 8, G))
    return fmean(predictions) if predictions else 0.0
