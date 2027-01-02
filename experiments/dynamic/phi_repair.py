"""Child-process rewrites for the benchmark's Phi-4 logits-only inference path."""
import inspect
import textwrap
from bio_repair import replace_source


def replace_region(owner, name, start, stop, new):
    src = textwrap.dedent(inspect.getsource(getattr(owner, name)))
    pos = src.index(start)
    end = src.index(stop, pos)
    replace_source(owner, name, [(src[pos:end], new)])


def specialize(net, rotary):
    from mindone.transformers.models.phi3 import modeling_phi3 as phi
    from benchmark_models.huggingface import graphmend_cases as cases

    assert not net.training and not net.config.use_cache
    assert not net.config.output_attentions and not net.config.output_hidden_states
    assert net.config._attn_implementation == "eager"
    assert len(net.model.layers) == 32
    net.config.return_dict = False  # infer_step selects logits at index zero
    rotary.__qualname__ = "Phi4LongRoPEWithOriginalDC.construct"
    # Without cached keys or a 4-D input mask, all source columns participate.
    replace_region(phi.Phi3Model, "_update_causal_mask", "    past_seen_tokens =", "    return causal_mask",
                   """    b, n = attention_mask.shape
    if past_key_values is not None or n != input_tensor.shape[1]:
        raise ValueError("requires a full 2-D mask and no cache")
    minimum = dtype_to_min(input_tensor.dtype)
    causal_mask = ops.full((n, n), fill_value=minimum, dtype=input_tensor.dtype)
    causal_mask = ops.triu(causal_mask, diagonal=1)
    causal_mask = causal_mask * (ops.arange(n) > cache_position.reshape((-1, 1)))
    causal_mask = causal_mask.reshape((1, 1, n, n)).broadcast_to((b, 1, n, n))
    padding = causal_mask + attention_mask.reshape((b, 1, 1, n)) == 0
    causal_mask = causal_mask.masked_fill(padding, minimum)
""")
    replace_region(phi.Phi3Attention, "construct", "    query_states = qkv[", "    query_states = ops.swapaxes",
                   """    width = self.num_key_value_heads * self.head_dim
    query_states, key_states, value_states = ops.split(qkv, (query_pos, width, width), axis=-1)
""")
    replace_source(phi, "repeat_kv", [
        ("hidden_states[:, :, None, :, :]", "ops.expand_dims(hidden_states, 2)")])
    replace_region(phi, "eager_attention_forward", "    if attention_mask is not None:", "    attn_weights = mint.softmax",
                   "    attn_weights = attn_weights + attention_mask\n")
    # Split rotary and unrotated features separately; do not change the
    # runtime position threshold or specialize to either side of it.
    replace_region(cases, "apply_phi4_partial_rotary", "    q_rot, q_pass =", "    return ops.cat",
                   """    q_rot, q_pass = ops.split(q, (rotary_dim, q.shape[-1] - rotary_dim), axis=-1)
    k_rot, k_pass = ops.split(k, (rotary_dim, k.shape[-1] - rotary_dim), axis=-1)
    q1, q2 = ops.chunk(q_rot, 2, -1)
    k1, k2 = ops.chunk(k_rot, 2, -1)
    q_rot = q_rot * cos + ops.cat((-q2, q1), axis=-1) * sin
    k_rot = k_rot * cos + ops.cat((-k2, k1), axis=-1) * sin
""")
    phi.apply_rotary_pos_emb = cases.apply_phi4_partial_rotary
    replace_source(phi.Phi3Model, "construct", [
        ("return tuple(v for v in [hidden_states, next_cache, all_hidden_states, all_self_attns] if v is not None)",
         "return (hidden_states,)")])
