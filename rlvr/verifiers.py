"""Integer and final-line verifiers."""

import re


_INTEGER_PATTERN = r"(?:0|-?[1-9][0-9]*)"
_INTEGER = re.compile(_INTEGER_PATTERN)
_ANSWER_LABEL = "Đáp số:"
_FINAL_LINE = re.compile(rf"{_ANSWER_LABEL} ({_INTEGER_PATTERN})")


def weak_verifier(text: str, answer: str) -> float:
    numbers = re.findall(r"-?[0-9]+", text)
    if not numbers:
        return 0.0
    try:
        return float(int(numbers[-1]) == int(answer))
    except ValueError:
        return 0.0


def verify_integer(text: str, answer: str) -> float:
    """Chấm hợp đồng C0, xem slide 70.

    Bỏ whitespace Unicode ở hai đầu text. Chấp nhận đúng một chuỗi
    số nguyên ASCII chuẩn gồm 0 hoặc dấu trừ tùy chọn và chữ số đầu từ
    1 đến 9. Không chấp nhận dấu cộng, số 0 đầu, -0 hoặc whitespace
    bên trong. answer phải là str chuẩn nguyên, không có whitespace.
    So đúng chuỗi chuẩn với answer. Trả float 1.0 nếu đúng, 0.0 nếu
    còn lại, kể cả text/answer không phải str. Ví dụ 012 so với 12 cho 0.0.
    """
    if not isinstance(text, str) or not isinstance(answer, str):
        return 0.0
    value = text.strip()
    return float(value == answer and _INTEGER.fullmatch(value) is not None)


def parse_final_line(text: str) -> int | None:
    """Đọc định dạng C1 và trả int hoặc None, xem slide 70 và 73.

    Tách text bằng splitlines và bỏ qua dòng chỉ có whitespace khi tìm
    dòng cuối. Dòng cuối phải bắt đầu ở cột đầu bằng đúng nhãn Đáp số,
    dấu hai chấm, một dấu cách ASCII và đúng một số nguyên ASCII chuẩn
    theo C0. Không trim dòng này. Chỉ một dòng được bắt đầu bằng nhãn
    Đáp số: sau khi bỏ whitespace đầu dòng, kể cả dòng nhãn sai dạng.
    Text không phải str, thiếu dòng cuối hợp lệ hoặc giá trị không chuyển
    được thành int cho None. Ví dụ 'Tính 7 + 5.\nĐáp số: 12\n' trả 12.
    """
    if not isinstance(text, str):
        return None
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return None
    match = _FINAL_LINE.fullmatch(lines[-1])
    if match is None or any(line.lstrip().startswith(_ANSWER_LABEL) for line in lines[:-1]):
        return None
    try:
        return int(match[1])
    except ValueError:
        return None


def verify_final_line(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm hợp đồng C1, xem slide 70 và 73.

    Nhận text, answer str nguyên chuẩn C0 và truncated kiểu bool. Trả
    float 1.0 khi parse_final_line trả giá trị khớp answer và truncated
    là False. Hợp đồng sai, đối số sai kiểu, answer không chuẩn hoặc
    truncated=True nhận 0.0. Ví dụ 'Đáp số: 12' với answer '12' và
    truncated=True nhận 0.0.
    """
    if truncated is not False or not isinstance(answer, str):
        return 0.0
    value = parse_final_line(text)
    return float(value is not None and str(value) == answer)


def _is_token_id(value) -> bool:
    return type(value) is int and value >= 0


def _validate_token_ids(ids):
    if not isinstance(ids, list) or any(not _is_token_id(token_id) for token_id in ids):
        raise ValueError("Token ID phải là danh sách số nguyên không âm.")


def _validate_max_len(max_len):
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là số nguyên dương.")


def is_truncated(completion_ids: list[int], eos_token_id: int, max_len: int) -> bool:
    """Xét completion thô đã cắt padding sau EOS, xem slide 64.

    completion_ids là list token ID kiểu int không âm, eos_token_id là
    int không âm, max_len là int dương. Không nhận bool làm token ID,
    EOS hoặc giới hạn. Dữ liệu ngoài miền gây ValueError. Trả bool True
    nếu độ dài ≥ max_len và thiếu EOS ở mọi vị trí. List rỗng trả False.
    Ví dụ [0, 0] với EOS 1 và max_len=2 trả True, [0, 1] trả False.
    """
    _validate_token_ids(completion_ids)
    _validate_max_len(max_len)
    if not _is_token_id(eos_token_id):
        raise ValueError("eos_token_id phải là số nguyên không âm.")
    return len(completion_ids) >= max_len and eos_token_id not in completion_ids
