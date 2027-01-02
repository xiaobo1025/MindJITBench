"""BioGPT no-cache inference only. All replacements live in one probe process."""
import inspect
import textwrap
from pathlib import Path


def replace_source(owner, name, substitutions):
    """Keep the original function globals and top-level module for PIJit."""
    fn = getattr(owner, name)
    src = textwrap.dedent(inspect.getsource(fn))
    src = src[src.index("def " + name + "("):]  # Skip documentation decorators.
    for before, after in substitutions:
        assert src.count(before) == 1, before
        src = src.replace(before, after)
    path = Path(f"{owner.__name__}_{name}.py")
    if fn.__closure__:
        assert fn.__code__.co_freevars == ("__class__",)
        src = "class Variant:\n" + textwrap.indent(src, "    ")
    path.write_text(src)
    namespace = {}
    exec(compile(src, str(path.resolve()), "exec"), fn.__globals__, namespace)
    if fn.__closure__:
        fn.__code__ = getattr(namespace["Variant"], name).__code__
    else:
        # PI get_method_info splits the qualified name into class and method.
        namespace[name].__qualname__ = fn.__qualname__
        setattr(owner, name, namespace[name])


def eliminate_slices():
    from mindone.transformers import modeling_attn_mask_utils as masks
    from mindone.transformers.models.biogpt import modeling_biogpt as bio

    # No cached keys imply positions[:, 0:] is the identity. Keep super() bound
    # to the actual positional embedding class in the new function.
    replace_source(bio.BioGptLearnedPositionalEmbedding, "construct", [
        ("positions = positions[:, past_key_values_length:]",
         "if past_key_values_length != 0:\n        raise ValueError('requires no cache')"),
    ])
    replace_source(masks, "_make_causal_mask", [
        ("mask[None, None, :, :]", "mask.reshape((1, 1, tgt_len, tgt_len))"),
    ])
    replace_source(masks, "_expand_mask", [
        ("mask[:, None, None, :]", "mask.reshape((bsz, 1, 1, src_len))"),
    ])


def local_axes():
    """Use the same permutations as explicit_axes, inside the original module."""
    from mindone.transformers.models.biogpt.modeling_biogpt import BioGptAttention
    replace_source(BioGptAttention, "_shape", [
        (".transpose(1, 2)", ".transpose((0, 2, 1, 3))"),
    ])
    replace_source(BioGptAttention, "construct", [
        ("key_states.transpose(1, 2)", "key_states.transpose((0, 2, 1))"),
        ("attn_output.transpose(1, 2)", "attn_output.transpose((0, 2, 1, 3))"),
    ])


def fixed_output():
    """With all optional outputs disabled, avoid a generator over None values."""
    from mindone.transformers.models.biogpt import modeling_biogpt as bio
    src = textwrap.dedent(inspect.getsource(bio.BioGptModel.construct))
    start = src.index("return tuple(")
    stop = src.index("return BaseModelOutput", start)
    replace_source(bio.BioGptModel, "construct", [
        (src[start:stop], "if use_cache or output_attentions or output_hidden_states:\n"
                          "            raise ValueError('requires logits only')\n"
                          "        return (hidden_states,)\n    "),
    ])


def mask_guard():
    from mindone.transformers import modeling_attn_mask_utils as masks
    predicate = "(input_shape[-1] > 1 or sliding_window is not None) and is_causal"
    assert "if " + predicate + ":" in inspect.getsource(masks.to_4d)
    replace_source(masks, "to_4d", [
        ("if causal_4d_mask is not None:", f"if {predicate}:"),
    ])


def required_mask():
    # The tested adapter always supplies a rank-four mask to decoder attention.
    from mindone.transformers.models.biogpt.modeling_biogpt import BioGptAttention
    src = textwrap.dedent(inspect.getsource(BioGptAttention.construct))
    start = src.index("    if attention_mask is not None:")
    stop = src.index("    attn_weights = mindspore.mint.nn.functional.softmax", start)
    body = src[start:stop].split("\n", 1)[1]
    replace_source(BioGptAttention, "construct", [
        (src[start:stop], textwrap.indent(textwrap.dedent(body), "    ")),
    ])
