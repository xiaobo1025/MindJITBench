"""PyTorch 2 论文 HuggingFace 高优先级 workload。"""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
from mindspore import ParameterTuple, Tensor, nn

from common.torchbench_port.common import BenchmarkCase
from benchmark_models.torchbench.models.hf_full_models import MaskedLanguageModel, Gpt2LanguageModel
from .seq2seq_models import T5ForConditionalGeneration, BartForConditionalGeneration, BartAttention


class QuestionAnsweringModel(nn.Cell):
    def __init__(self, backbone, hidden=768):
        super().__init__()
        self.backbone = backbone
        self.qa = mint.nn.Linear(hidden, 2)
    def construct(self, tokens):
        return self.qa(self.backbone.encode(tokens))


class CausalGpt2Block(nn.Cell):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm((768,)), nn.LayerNorm((768,))
        self.attn = BartAttention(768, 12)
        self.mlp = nn.SequentialCell(mint.nn.Linear(768, 3072), nn.GELU(), mint.nn.Linear(3072, 768))
    def construct(self, x, causal):
        n = self.norm1(x); x = x + self.attn(n, n, causal)
        return x + self.mlp(self.norm2(x))


class Gpt2SequenceClassification(nn.Cell):
    def __init__(self):
        super().__init__()
        self.token, self.position = nn.Embedding(50257, 768), nn.Embedding(1024, 768)
        self.position_ids = Tensor(np.arange(1024)[None, :], ms.int32)
        self.blocks = nn.CellList([CausalGpt2Block() for _ in range(12)])
        self.norm = nn.LayerNorm((768,)); self.score = mint.nn.Linear(768, 2, bias=False)
        self.causal = Tensor(np.triu(np.full((1024,1024), -1e4, np.float32), 1)[None,None,:,:])
    def construct(self, tokens):
        x = self.token(tokens) + self.position(self.position_ids)
        for block in self.blocks: x = block(x, self.causal)
        return self.score(self.norm(x)[:, -1, :])


class _TokenCase(BenchmarkCase):
    default_mode = "infer"
    vocab_size, seq_len = 30522, 512
    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode, batch_size)
        rng=np.random.default_rng(23)
        self.model=self.create_model()
        self.tokens=Tensor(rng.integers(0,self.vocab_size,(self.batch_size,self.seq_len)),ms.int32)
        if self.mode == "train":
            self.params=ParameterTuple(self.model.trainable_params())
            self.grad_fn=ms.value_and_grad(lambda x: mint.mean(self.model(x)**2),None,self.params)
    def infer_step(self):
        self.model.set_train(False); return self.model(self.tokens)
    def train_step(self):
        self.model.set_train(True); loss,_=self.grad_fn(self.tokens); return loss


class BertForQuestionAnsweringBenchmark(_TokenCase):
    name, default_batch_size = "BertForQuestionAnswering", 32
    def create_model(self):
        return QuestionAnsweringModel(MaskedLanguageModel(30522,512,768,12,12,3072,type_vocab_size=2))


class DistilBertForQuestionAnsweringBenchmark(_TokenCase):
    name, default_batch_size = "DistilBertForQuestionAnswering", 512
    def create_model(self):
        return QuestionAnsweringModel(MaskedLanguageModel(30522,512,768,6,12,3072))


class Gpt2ForSequenceClassificationBenchmark(_TokenCase):
    name, default_batch_size = "GPT2ForSequenceClassification", 8
    vocab_size, seq_len = 50257, 1024
    def create_model(self): return Gpt2SequenceClassification()


class CamemBertBenchmark(_TokenCase):
    name, default_batch_size = "CamemBert", 32
    vocab_size = 32005
    def create_model(self):
        return MaskedLanguageModel(32005,512,768,12,12,3072,position_size=514,type_vocab_size=1,position_offset=2)


class T5ForConditionalGenerationBenchmark(BenchmarkCase):
    name, default_mode, default_batch_size = "T5ForConditionalGeneration", "infer", 8
    vocab_size, seq_len = 32128, 1024
    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode,batch_size); rng=np.random.default_rng(23)
        ids=Tensor(rng.integers(0,self.vocab_size,(self.batch_size,self.seq_len)),ms.int32)
        self.input_ids,self.decoder_input_ids=ids,ids
        self.model=T5ForConditionalGeneration(32128,1024,512,2048,6,8,64)
        if self.mode == "train":
            self.params=ParameterTuple(self.model.trainable_params())
            self.grad_fn=ms.value_and_grad(lambda x,y: mint.mean(self.model(x,y)**2),None,self.params)
    def infer_step(self):
        self.model.set_train(False); return self.model(self.input_ids,self.decoder_input_ids)
    def train_step(self):
        self.model.set_train(True); loss,_=self.grad_fn(self.input_ids,self.decoder_input_ids); return loss


class BartForConditionalGenerationBenchmark(BenchmarkCase):
    name, default_mode, default_batch_size = "BartForConditionalGeneration", "infer", 4
    vocab_size, seq_len = 50265, 1024
    def __init__(self, mode=None, batch_size=None):
        super().__init__(mode,batch_size); rng=np.random.default_rng(23)
        ids=rng.integers(0,self.vocab_size,(self.batch_size,self.seq_len),dtype=np.int32); ids[:,-1]=2
        self.input_ids=Tensor(ids,ms.int32); self.decoder_input_ids=Tensor(ids.copy(),ms.int32)
        self.model=BartForConditionalGeneration(50265,1024,1024,4096,12,12,16)
        if self.mode == "train":
            self.params=ParameterTuple(self.model.trainable_params())
            self.grad_fn=ms.value_and_grad(lambda x,y: mint.mean(self.model(x,y)**2),None,self.params)
    def infer_step(self):
        self.model.set_train(False); return self.model(self.input_ids,self.decoder_input_ids)
    def train_step(self):
        self.model.set_train(True); loss,_=self.grad_fn(self.input_ids,self.decoder_input_ids); return loss
