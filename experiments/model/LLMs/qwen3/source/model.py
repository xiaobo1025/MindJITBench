from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

DEFAULT_MODEL_PATH = Path(os.environ.get("QWEN3_MODEL_PATH", "/home/ma-user/work/models/Qwen3-0.6B-Base"))
DEFAULT_MINDONE_PATH = Path(os.environ.get("MINDONE_PATH", "/home/ma-user/work/mindone"))
DEFAULT_BATCH_SIZE = int(os.environ.get("QWEN3_BATCH_SIZE", "1"))
DEFAULT_SEQ_LEN = int(os.environ.get("QWEN3_SEQ_LEN", "256"))
DEFAULT_LOGITS_TO_KEEP = int(os.environ.get("QWEN3_LOGITS_TO_KEEP", "1"))
DEFAULT_DTYPE = os.environ.get("QWEN3_DTYPE", "float16")
DEFAULT_ATTENTION_IMPLEMENTATION = os.environ.get("QWEN3_ATTENTION_IMPLEMENTATION", "flash_attention_2")


def install_minimal_mindone_packages(mindone_path: Path) -> None:
    # 只挂载 Qwen3 forward 需要的 MindOne transformer 包，避免导入 MindOne
    # 顶层扩散模型依赖和可选依赖。
    import importlib.machinery
    import types
    import typing

    package_root = Path(mindone_path).resolve() / "mindone"
    packages = {
        "mindone": package_root,
        "mindone.transformers": package_root / "transformers",
        "mindone.transformers.models": package_root / "transformers" / "models",
    }
    for name, package_path in packages.items():
        module = types.ModuleType(name)
        module.__path__ = [str(package_path)]
        module.__package__ = name
        module.__spec__ = importlib.machinery.ModuleSpec(name, loader=None, is_package=True)
        sys.modules[name] = module
    sys.modules["mindone.transformers"].__version__ = "4.57.1"

    processing_utils = types.ModuleType("mindone.transformers.processing_utils")
    processing_utils.Unpack = typing.Unpack
    sys.modules["mindone.transformers.processing_utils"] = processing_utils

    import transformers.dynamic_module_utils as dynamic_module_utils

    if not hasattr(dynamic_module_utils, "check_python_requirements"):
        def check_python_requirements(*_args, **_kwargs):
            raise RuntimeError(
                "Custom generation requires transformers==4.57.1; "
                "this benchmark only supports direct Qwen3 forward"
            )

        dynamic_module_utils.check_python_requirements = check_python_requirements


class Qwen3Forward:
    def __init__(self):
        import mindspore as ms

        model_path = DEFAULT_MODEL_PATH.expanduser().resolve()
        mindone_path = DEFAULT_MINDONE_PATH.expanduser().resolve()
        if not model_path.is_dir():
            raise FileNotFoundError(f"Qwen3 model directory not found: {model_path}")
        if not mindone_path.is_dir():
            raise FileNotFoundError(f"MindOne directory not found: {mindone_path}")

        os.environ.pop("RANK_TABLE_FILE", None)
        sys.path.insert(0, str(mindone_path))
        install_minimal_mindone_packages(mindone_path)
        from mindone.transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

        dtype = ms.float16 if DEFAULT_DTYPE == "float16" else ms.bfloat16
        self.model = Qwen3ForCausalLM.from_pretrained(
            str(model_path),
            attn_implementation=DEFAULT_ATTENTION_IMPLEMENTATION,
            dtype=dtype,
        )
        self.model.set_train(False)
        self.model.config.use_cache = False

    def set_train(self, mode: bool):
        self.model.set_train(mode)

    def __call__(self, input_ids, attention_mask):
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
            logits_to_keep=DEFAULT_LOGITS_TO_KEEP,
        )
        return outputs[0]


def create_model():
    return Qwen3Forward()


def make_inputs(seed: int):
    import mindspore as ms
    from mindspore import Tensor

    rng = np.random.default_rng(seed)
    # 直接使用 Qwen3 vocab 范围；如果模型配置变化，forward 仍会在加载时校验。
    vocab_size = int(os.environ.get("QWEN3_VOCAB_SIZE", "151936"))
    input_ids = Tensor(
        rng.integers(
            0,
            vocab_size,
            size=(DEFAULT_BATCH_SIZE, DEFAULT_SEQ_LEN),
            dtype=np.int32,
        ),
        ms.int32,
    )
    attention_mask = Tensor(
        np.ones((DEFAULT_BATCH_SIZE, DEFAULT_SEQ_LEN), dtype=np.bool_),
        ms.bool_,
    )
    return input_ids, attention_mask
