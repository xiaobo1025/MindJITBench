"""Small branch-changing replays. Both use the actual model's predicate."""
import ast
import importlib.util
import inspect
import sys
import textwrap
from pathlib import Path

import numpy as np
import mindspore as ms
from mindspore import ops
from ablate import GUARD, src


def load(source):
    path = Path.cwd() / "replay.py"
    path.write_text("import math\nimport numpy as np\nimport mindspore as ms\nfrom mindspore import ops\n" + source)
    spec = importlib.util.spec_from_file_location("replay", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def bart_guard():
    # Extract the exact last conditional and return. Include finite > clamp values
    # so unconditional clipping and per-element replacement both fail this test.
    body = ast.parse(textwrap.dedent(inspect.getsource(src.BartEncoderBlock.construct))).body[0].body
    assert isinstance(body[-2], ast.If) and "isinf" in ast.unparse(body[-2])
    original = textwrap.indent(ast.unparse(body[-2:]), "    ")
    mod = load(f"def original(x):\n{original}\n\ndef rewrite(x):\n" +
               textwrap.indent(textwrap.dedent(GUARD), "    ") + "    return x\n")
    inputs = {}
    for label, value in zip("ABCD", [0., np.inf, np.nan, -np.inf]):
        x = np.zeros((1, 1024, 768), np.float16)
        x[0, 0, :3] = [value, 65504., -65504.]
        inputs[label] = (ms.Tensor(x),)
    return mod.original, mod.rewrite, inputs


def rope(precompute=False, reshape=False, restore_if=False):
    from benchmark_models.huggingface.graphmend_cases import (
        Phi4LongRoPEWithOriginalDC, _phi4_mini_config)
    original = Phi4LongRoPEWithOriginalDC(_phi4_mini_config())
    source = textwrap.dedent(inspect.getsource(original.construct))
    guard = ast.parse(source).body[0].body[1]
    assert isinstance(guard, ast.If) and "original_max_position_embeddings" in ast.unparse(guard.test)
    lines = source.splitlines(True)
    lines[guard.lineno-1:guard.end_lineno] = [
        "    ext_factors = ops.where(seq_len > self.original_max_position_embeddings,\n",
        "                            ms.Tensor(self.long_factor, dtype=ms.float32),\n",
        "                            ms.Tensor(self.short_factor, dtype=ms.float32))\n"]
    if precompute:
        # The factors and rotary base are configuration constants. Evaluate just
        # the two frequency vectors once, in the original dtype and op order.
        exponent = ops.arange(0, original.dim, 2, dtype=ms.int64).float() / original.dim
        for which in ("short", "long"):
            factors = ms.Tensor(getattr(original, which + "_factor"), ms.float32)
            setattr(original, which + "_freq", 1.0 / (factors * original.base**exponent))
        end = next(i for i, line in enumerate(lines) if line.startswith("    inv_freq_expanded ="))
        lines[guard.lineno-1:end] = [
            "    inv_freq = ops.where(seq_len > self.original_max_position_embeddings,\n",
            "                         self.long_freq, self.short_freq)\n"]
        if restore_if:
            # Negative control: keep both precomputed vectors, change only selection.
            lines[guard.lineno-1:guard.lineno+1] = [
                "    if seq_len > self.original_max_position_embeddings:\n",
                "        inv_freq = self.long_freq\n",
                "    else:\n",
                "        inv_freq = self.short_freq\n"]
    source = "".join(lines)
    if reshape:
        assert precompute
        assert "inv_freq[None, :, None]" in source and "position_ids[:, None, :]" in source
        source = source.replace("inv_freq[None, :, None]", "inv_freq.reshape((1, -1, 1))")
        source = source.replace("position_ids[:, None, :]", "ops.expand_dims(position_ids, 1)")
    mod = load(source)
    x = ops.zeros((1, 8, 512, 128), ms.float32)
    inputs = {key: (x, ms.Tensor(np.arange(end-512, end, dtype=np.int32)[None, :]))
              for key, end in zip("ABC", [512, 4096, 4097])}
    return original.construct, mod.construct.__get__(original), inputs


def explicit_axes():
    """Second BioGPT intervention. Only call after computing original outputs."""
    from mindone.transformers.models.biogpt.modeling_biogpt import BioGptAttention
    source = inspect.getsource(BioGptAttention._shape) + inspect.getsource(BioGptAttention.construct)
    assert source.count(".transpose(1, 2)") == 3
    source = source.replace("key_states.transpose(1, 2)", "key_states.transpose((0, 2, 1))")
    assert source.count(".transpose(1, 2)") == 2
    source = source.replace(".transpose(1, 2)", ".transpose((0, 2, 1, 3))")
    mod = load("from typing import Optional, Tuple\nimport mindspore\nclass Attention:\n" + source)
    BioGptAttention._shape = mod.Attention._shape
    BioGptAttention.construct = mod.Attention.construct
