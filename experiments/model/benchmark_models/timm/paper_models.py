"""PyTorch 2 论文 TIMM 高优先级完整模型。"""
from __future__ import annotations

import numpy as np
import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as F
from mindspore import Parameter, ParameterTuple, Tensor, nn

from common.torchbench_port.common import BenchmarkCase
from common.torchbench_port.models.vision import MnasNet
from .models import DeiTBlock


class ConvMixerLayer(nn.Cell):
    def __init__(self, dim, kernel=9):
        super().__init__()
        self.dw=nn.SequentialCell(mint.nn.Conv2d(dim,dim,kernel,padding=kernel//2,groups=dim),nn.GELU(),nn.BatchNorm2d(dim))
        self.pw=nn.SequentialCell(mint.nn.Conv2d(dim,dim,1),nn.GELU(),nn.BatchNorm2d(dim))
    def construct(self,x): return self.pw(x+self.dw(x))


class ConvMixer76832(nn.Cell):
    def __init__(self):
        super().__init__()
        self.stem=nn.SequentialCell(mint.nn.Conv2d(3,768,7,stride=7),nn.GELU(),nn.BatchNorm2d(768))
        self.blocks=nn.SequentialCell(*[ConvMixerLayer(768,9) for _ in range(32)])
        self.flat=mint.nn.Flatten(); self.head=mint.nn.Linear(768,1000)
    def construct(self,x):
        return self.head(self.flat(F.adaptive_avg_pool2d(self.blocks(self.stem(x)),(1,1))))


class ViTBasePatch16(nn.Cell):
    def __init__(self):
        super().__init__(); hidden=768
        self.patch=mint.nn.Conv2d(3,hidden,16,stride=16)
        self.cls=Parameter(Tensor(np.zeros((1,1,hidden),np.float32)),name="cls_token")
        self.pos=Parameter(Tensor(np.zeros((1,197,hidden),np.float32)),name="pos_embed")
        self.blocks=nn.SequentialCell(*[DeiTBlock(hidden,12) for _ in range(12)])
        self.norm=nn.LayerNorm((hidden,)); self.head=mint.nn.Linear(hidden,1000)
    def construct(self,x):
        x=self.patch(x); b=x.shape[0]
        x=x.reshape((b,768,-1)).transpose((0,2,1))
        x=mint.cat((mint.tile(self.cls,(b,1,1)),x),dim=1)+self.pos
        return self.head(self.norm(self.blocks(x))[:,0])


class RegNetYBlock(nn.Cell):
    def __init__(self,cin,cout,stride=1,group_width=8):
        super().__init__(); groups=cout//group_width
        self.conv1=nn.SequentialCell(mint.nn.Conv2d(cin,cout,1,bias=False),nn.BatchNorm2d(cout),nn.ReLU())
        self.conv2=nn.SequentialCell(mint.nn.Conv2d(cout,cout,3,stride=stride,padding=1,groups=groups,bias=False),nn.BatchNorm2d(cout),nn.ReLU())
        se_hidden=max(1,cin//4)
        self.se1=mint.nn.Conv2d(cout,se_hidden,1); self.se2=mint.nn.Conv2d(se_hidden,cout,1); self.relu=nn.ReLU()
        self.proj=None if stride==1 and cin==cout else nn.SequentialCell(mint.nn.Conv2d(cin,cout,1,stride=stride,bias=False),nn.BatchNorm2d(cout))
    def construct(self,x):
        y=self.conv2(self.conv1(x)); s=F.adaptive_avg_pool2d(y,(1,1)); s=mint.sigmoid(self.se2(self.relu(self.se1(s))))
        return self.relu(y*s+(x if self.proj is None else self.proj(x)))


class RegNetY002(nn.Cell):
    def __init__(self):
        super().__init__(); self.stem=nn.SequentialCell(mint.nn.Conv2d(3,32,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(32),nn.ReLU())
        stages=[]; cin=32
        for width,depth in zip((24,56,152,368),(1,1,4,7)):
            blocks=[RegNetYBlock(cin,width,2)]+[RegNetYBlock(width,width) for _ in range(depth-1)]
            stages.append(nn.SequentialCell(*blocks)); cin=width
        self.s1,self.s2,self.s3,self.s4=stages; self.flat=mint.nn.Flatten(); self.head=mint.nn.Linear(368,1000)
    def construct(self,x):
        x=self.s4(self.s3(self.s2(self.s1(self.stem(x)))))
        return self.head(self.flat(F.adaptive_avg_pool2d(x,(1,1))))


class _PaperTimmCase(BenchmarkCase):
    default_mode, default_batch_size="infer",128
    def __init__(self,mode=None,batch_size=None):
        super().__init__(mode,batch_size); rng=np.random.default_rng(29)
        self.inputs=Tensor(rng.standard_normal((self.batch_size,3,224,224)),ms.float32)
        if self.mode=="train":
            self.labels=Tensor(rng.integers(0,1000,self.batch_size),ms.int32); self.loss=nn.SoftmaxCrossEntropyWithLogits(sparse=True,reduction="mean")
            self.params=ParameterTuple(self.model.trainable_params()); self.grad_fn=ms.value_and_grad(lambda x,y:self.loss(self.model(x),y),None,self.params)
    def infer_step(self): self.model.set_train(False); return self.model(self.inputs)
    def train_step(self): self.model.set_train(True); loss,_=self.grad_fn(self.inputs,self.labels); return loss


class ConvMixer76832Benchmark(_PaperTimmCase):
    name, default_batch_size="convmixer_768_32",64
    def __init__(self,mode=None,batch_size=None): self.model=ConvMixer76832(); super().__init__(mode,batch_size)
class MnasNet100Benchmark(_PaperTimmCase):
    name="mnasnet_100"
    def __init__(self,mode=None,batch_size=None): self.model=MnasNet(); super().__init__(mode,batch_size)
class RegNetY002Benchmark(_PaperTimmCase):
    name="regnety_002"
    def __init__(self,mode=None,batch_size=None): self.model=RegNetY002(); super().__init__(mode,batch_size)
class ViTBasePatch16Benchmark(_PaperTimmCase):
    name="vit_base_patch16_224"
    def __init__(self,mode=None,batch_size=None): self.model=ViTBasePatch16(); super().__init__(mode,batch_size)
