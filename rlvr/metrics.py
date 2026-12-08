"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import comb
from random import Random
from statistics import fmean

from .objectives import _is_finite_number


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if any(type(value) is not int for value in (n, c, k)) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Cần n, c, k nguyên với 1 ≤ k ≤ n và 0 ≤ c ≤ n.")
    if n - c < k:
        return 1.0

    total = comb(n, k)
    all_wrong = comb(n - c, k)
    return (total - all_wrong) / total


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if type(iters) is not int or iters < 1 or type(seed) is not int:
        raise ValueError("iters phải là số nguyên dương và seed phải là số nguyên.")
    if not all(isinstance(value, dict) for value in (a, b, families)):
        raise ValueError("a, b và families phải là dict.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys():
        raise ValueError("a, b và families phải có cùng tập ID khác rỗng.")
    if any(not isinstance(task_id, str) or not task_id for task_id in a):
        raise ValueError("ID phải là chuỗi khác rỗng.")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        family = families[task_id]
        if not isinstance(family, str) or not family:
            raise ValueError(f"Tên họ phải là chuỗi khác rỗng cho ID {task_id!r}.")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError(f"Điểm của hai checkpoint phải hữu hạn cho ID {task_id!r}.")
        by_family[family].append(a[task_id] - b[task_id])

    strata = [by_family[family] for family in sorted(by_family)]
    point = fmean(delta for stratum in strata for delta in stratum)
    rng = Random(seed)
    replicates = [
        fmean(stratum[rng.randrange(len(stratum))] for stratum in strata for _ in stratum)
        for _ in range(iters)
    ]
    replicates.sort()

    # Nearest-rank cho phân vị 1/40 và 39/40, đổi sang chỉ số bắt đầu từ 0.
    lo = (iters - 1) // 40
    hi = (39 * iters - 1) // 40
    return point, replicates[lo], replicates[hi]


def _summarize_groups(groups, k_list):
    counts = []
    greedy_scores = []
    rows = []
    for group in groups:
        sampled = [row for row in group if not row["greedy"]]
        counts.append((len(sampled), sum(row["correct"] for row in sampled)))
        greedy_scores.extend(row["correct"] for row in group if row["greedy"])
        rows.extend(group)

    metrics = {f"pass_at_{k}": fmean(pass_at_k(n, c, k) for n, c in counts) for k in k_list}
    metrics.update(
        greedy_accuracy=fmean(greedy_scores),
        format_rate=fmean(row["formatted"] for row in rows),
        truncation_rate=fmean(row["truncated"] for row in rows),
        mean_length=fmean(row["length"] for row in rows),
    )
    return metrics


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là danh sách completion.")
    if not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray)):
        raise ValueError("k_list phải là dãy số nguyên dương.")
    if any(type(k) is not int or k < 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("Các giá trị k phải nguyên dương và khác nhau.")

    by_checkpoint = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi completion phải là dict.")
        for field in ("checkpoint", "family", "id"):
            if not isinstance(row.get(field), str) or not row[field]:
                raise ValueError(f"{field} phải là chuỗi khác rỗng.")
        for field in ("sample_idx", "length"):
            if type(row.get(field)) is not int or row[field] < 0:
                raise ValueError(f"{field} phải là số nguyên không âm.")
        for field in ("greedy", "formatted", "truncated"):
            if type(row.get(field)) is not bool:
                raise ValueError(f"{field} phải là bool.")
        if type(row.get("correct")) is not int or row["correct"] not in (0, 1):
            raise ValueError("correct phải là số nguyên 0 hoặc 1.")
        by_checkpoint[row["checkpoint"]][row["id"]].append(row)

    min_samples = max(k_list, default=1)
    summaries = {}
    for checkpoint, groups in sorted(by_checkpoint.items()):
        by_family = defaultdict(list)
        for task_id, group in groups.items():
            family = group[0]["family"]
            if any(row["family"] != family for row in group):
                raise ValueError(f"Cặp {checkpoint}/{task_id} có nhiều họ bài.")
            if len({row["sample_idx"] for row in group}) != len(group):
                raise ValueError(f"Cặp {checkpoint}/{task_id} bị trùng sample_idx.")
            greedy_count = sum(row["greedy"] for row in group)
            if greedy_count != 1 or len(group) - greedy_count < min_samples:
                raise ValueError(f"Cặp {checkpoint}/{task_id} cần đúng một mẫu greedy và đủ mẫu thường.")
            by_family[family].append(group)

        summary = _summarize_groups(groups.values(), k_list)
        summary["by_family"] = {
            family: _summarize_groups(family_groups, k_list)
            for family, family_groups in sorted(by_family.items())
        }
        summaries[checkpoint] = summary
    return summaries
