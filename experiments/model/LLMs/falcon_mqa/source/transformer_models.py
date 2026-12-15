"""Complete reduced-width Transformer architectures backed by local MindOne."""
from __future__ import annotations
import importlib.util
import os
import sys
from pathlib import Path
import mindspore as ms
from mindspore import nn
MINDONE=Path(os.environ.get("MINDONE_PATH", "/home/ma-user/work/mindone"))
if str(MINDONE) not in sys.path: sys.path.insert(0,str(MINDONE))
QWEN3_HELPER=Path(__file__).resolve().parents[2] / "qwen3" / "source" / "model.py"
def prepare_mindone():
    if not MINDONE.is_dir():
        raise FileNotFoundError(f"MindOne directory not found: {MINDONE}")
    spec=importlib.util.spec_from_file_location("_qwen3_mindone_helper", QWEN3_HELPER)
    helper=importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(helper)
    helper.install_minimal_mindone_packages(MINDONE)
class CausalLMForward(nn.Cell):
    def __init__(self,model): super().__init__(); self.model=model
    def construct(self,input_ids,attention_mask): return self.model(input_ids=input_ids,attention_mask=attention_mask,use_cache=False)[0]
class T5Forward(nn.Cell):
    def __init__(self,model): super().__init__(); self.model=model
    def construct(self,input_ids,attention_mask,decoder_input_ids,decoder_attention_mask): return self.model(input_ids=input_ids,attention_mask=attention_mask,decoder_input_ids=decoder_input_ids,decoder_attention_mask=decoder_attention_mask,use_cache=False)[0]
def falcon_mqa():
    prepare_mindone()
    from transformers import FalconConfig
    from mindone.transformers.models.falcon.modeling_falcon import FalconForCausalLM
    return CausalLMForward(FalconForCausalLM(FalconConfig(vocab_size=4096,hidden_size=512,num_hidden_layers=12,num_attention_heads=8,multi_query=True,new_decoder_architecture=False,parallel_attn=True,max_position_embeddings=2048)))
def llama_swiglu_gqa():
    prepare_mindone()
    from transformers import LlamaConfig
    from mindone.transformers.models.llama.modeling_llama import LlamaForCausalLM
    return CausalLMForward(LlamaForCausalLM(LlamaConfig(vocab_size=4096,hidden_size=512,intermediate_size=1376,num_hidden_layers=12,num_attention_heads=8,num_key_value_heads=2,max_position_embeddings=2048,use_cache=False)))
def t5_geglu():
    prepare_mindone()
    from transformers import T5Config
    from mindone.transformers.models.t5.modeling_t5 import T5Model
    return T5Forward(T5Model(T5Config(vocab_size=4096,d_model=512,d_kv=64,d_ff=1376,num_layers=12,num_decoder_layers=12,num_heads=8,feed_forward_proj="gated-gelu",use_cache=False)))
def mixtral_moe():
    prepare_mindone()
    from transformers import MixtralConfig
    from mindone.transformers.models.mixtral.modeling_mixtral import MixtralForCausalLM
    return CausalLMForward(MixtralForCausalLM(MixtralConfig(vocab_size=4096,hidden_size=256,intermediate_size=512,num_hidden_layers=8,num_attention_heads=8,num_key_value_heads=2,num_local_experts=4,num_experts_per_tok=2,max_position_embeddings=2048,use_cache=False)))
