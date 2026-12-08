"""Build default GRPO and DAPO trainer configuration."""

from .prompting import CHAT_KWARGS


def _validate_profile_name(name: str) -> None:
    if not isinstance(name, str) or name not in ("grpo", "dapo"):
        raise ValueError("Profile phải là grpo hoặc dapo.")


def build_profile(name: str, out_dir: str, seed: int = 22) -> dict:
    """Trả dict mới chứa đúng kwargs GRPOConfig, xem slide 80–81.

    name là grpo hoặc dapo, out_dir là str khác rỗng và seed là int
    không âm (không nhận bool). Ngoài miền gây ValueError. Gán output_dir
    và seed theo đối số.

    Khóa hạ tầng chung (batch, sinh, optimizer, logging, template) lấy đúng
    tên và giá trị trong tests/fixtures/cp3/profile_fields.json; giữ
    fp16=False, bf16=False vì runner đặt precision và reward_weights sau.
    Batch sinh mỗi bước phải chia hết cho num_generations.

    Phần bạn tự quyết, mỗi profile đều phải có đủ bốn khóa:
      loss_type                   cách gộp loss của profile, dùng giá trị TRL
                                  khớp với aggregate_loss ở CP2
      epsilon, epsilon_high       cận clip dưới và trên; GRPO clip đối xứng,
                                  DAPO dùng Clip-Higher (slide 61 và bài báo DAPO)
      mask_truncated_completions  bool; DAPO loại completion bị cắt khỏi loss
    Tên trường theo GRPOConfig của TRL 1.19.0.
    """
    _validate_profile_name(name)
    if not isinstance(out_dir, str) or not out_dir:
        raise ValueError("out_dir phải là chuỗi khác rỗng.")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed phải là số nguyên không âm.")

    return {
        "output_dir": out_dir,
        "seed": seed,
        "max_steps": 60,
        "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 4,
        "num_generations": 8,
        "num_iterations": 2,
        "max_completion_length": 128,
        "temperature": 0.8,
        "top_k": 0,
        "top_p": 1.0,
        "chat_template_kwargs": dict(CHAT_KWARGS),
        "gradient_checkpointing": True,
        "learning_rate": 2e-5,
        "optim": "adamw_torch",
        "beta": 0.0,
        "importance_sampling_level": "token",
        "scale_rewards": "group",
        "logging_steps": 1,
        "report_to": "none",
        "remove_unused_columns": False,
        "use_vllm": False,
        "fp16": False,
        "bf16": False,
        "loss_type": name,
        "epsilon": 0.2,
        "epsilon_high": 0.28 if name == "dapo" else 0.2,
        "mask_truncated_completions": name == "dapo",
    }


def reward_setup(name: str) -> tuple[list[str], list[float]]:
    """Trả hai list mới gồm tên callback và trọng số, xem slide 64 và 79–81.

    name là grpo hoặc dapo, ngoài miền gây ValueError. Tên callback là tên
    hàm trong rlvr/rewards.py, xếp theo thứ tự khai báo trong tệp đó. GRPO
    chỉ dùng reward kiểm chứng và định dạng; DAPO thêm reward định hình độ
    dài. Trọng số là float, cùng chỉ số với callback, và mọi callback có
    trọng số bằng nhau, 1.0.
    """
    _validate_profile_name(name)
    callbacks = ["correctness_reward", "format_reward"]
    if name == "dapo":
        callbacks.append("overlong_penalty")
    return callbacks, [1.0] * len(callbacks)
