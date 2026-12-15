from __future__ import annotations

import mindspore as ms
import mindspore.mint as mint
import mindspore.mint.nn.functional as mint_nn
from mindspore import ParameterTuple, Tensor, nn
import numpy as np

from ..common import BenchmarkCase
from .attention import TransformerEncoderBlock


class ClipImageEncoder(nn.Cell):
    def __init__(self, embed_dim: int = 256):
        super().__init__()
        self.net = nn.SequentialCell(
            mint.nn.Conv2d(3, 32, kernel_size=7, stride=2, padding=3),
            nn.ReLU(),
            mint.nn.MaxPool2d(kernel_size=3, stride=2),
            mint.nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            mint.nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.proj = mint.nn.Linear(128, embed_dim)

    def construct(self, image: Tensor) -> Tensor:
        x = self.net(image)
        x = mint.mean(x, dim=2)
        x = mint.mean(x, dim=2)
        return self.proj(x)


class TextEncoder(nn.Cell):
    def __init__(self, vocab_size: int = 32768, seq_len: int = 64, embed_dim: int = 256):
        super().__init__()
        self.seq_len = seq_len
        self.token = nn.Embedding(vocab_size, embed_dim)
        self.pos = nn.Embedding(seq_len, embed_dim)
        self.block0 = TransformerEncoderBlock(embed_dim, 4, embed_dim * 4)
        self.block1 = TransformerEncoderBlock(embed_dim, 4, embed_dim * 4)
        self.positions = Tensor(np.arange(seq_len), ms.int32)

    def construct(self, tokens: Tensor) -> Tensor:
        x = self.token(tokens) + self.pos(self.positions)
        x = self.block0(x)
        x = self.block1(x)
        return mint.mean(x, dim=1)


class MultiModalClipNet(nn.Cell):
    def __init__(self, vocab_size: int = 32768, seq_len: int = 64, embed_dim: int = 256):
        super().__init__()
        self.image = ClipImageEncoder(embed_dim)
        self.text = TextEncoder(vocab_size, seq_len, embed_dim)
        self.logit_scale = Tensor(np.array(10.0), ms.float32)

    def construct(self, image: Tensor, tokens: Tensor) -> Tensor:
        image_embed = self.image(image)
        text_embed = self.text(tokens)
        return mint.matmul(image_embed, text_embed.transpose((1, 0))) * self.logit_scale


class Dalle2PriorNet(nn.Cell):
    def __init__(self, vocab_size: int = 32768, seq_len: int = 64, embed_dim: int = 256):
        super().__init__()
        self.text = TextEncoder(vocab_size, seq_len, embed_dim)
        self.prior = nn.SequentialCell(
            mint.nn.Linear(embed_dim * 2, 1024),
            nn.GELU(),
            mint.nn.Linear(1024, 1024),
            nn.GELU(),
            mint.nn.Linear(1024, embed_dim),
        )
        self.image_fc = mint.nn.Linear(embed_dim, 256 * 8 * 8)
        self.image_head = nn.SequentialCell(
            nn.GELU(),
            mint.nn.ConvTranspose2d(256, 128, 4, 2, padding=1),
            nn.ReLU(),
            mint.nn.ConvTranspose2d(128, 64, 4, 2, padding=1),
            nn.ReLU(),
            mint.nn.ConvTranspose2d(64, 3, 4, 2, padding=1),
            nn.Tanh(),
        )

    def construct(self, tokens: Tensor, noise: Tensor):
        text_embed = self.text(tokens)
        image_embed = self.prior(mint.cat((text_embed, noise), dim=1))
        image_state = self.image_fc(image_embed).reshape((tokens.shape[0], 256, 8, 8))
        return self.image_head(image_state), image_embed


class MultiModalClipBenchmark(BenchmarkCase):
    name = "multimodal_clip"
    default_mode = "infer"
    default_batch_size = 1

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = MultiModalClipNet()
        self.image = Tensor(rng.standard_normal((self.batch_size, 3, 224, 224)), ms.float32)
        self.tokens = Tensor(rng.integers(0, 32768, size=(self.batch_size, 64)), ms.int32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.learning_rate = 1e-3

            def forward_fn(image, tokens):
                logits = self.model(image, tokens)
                targets = mint.arange(logits.shape[0])
                return (mint_nn.cross_entropy(logits, targets) +
                        mint_nn.cross_entropy(logits.transpose((1, 0)), targets)) * 0.5

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        return self.model(self.image, self.tokens)

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.image, self.tokens)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss


class Dalle2Benchmark(BenchmarkCase):
    name = "dalle2"
    default_mode = "infer"
    default_batch_size = 1

    def __init__(self, mode: str | None = None, batch_size: int | None = None):
        super().__init__(mode, batch_size)
        rng = np.random.default_rng(17)
        self.model = Dalle2PriorNet()
        self.tokens = Tensor(rng.integers(0, 32768, size=(self.batch_size, 64)), ms.int32)
        self.noise = Tensor(rng.standard_normal((self.batch_size, 256)), ms.float32)
        if self.mode == "train":
            self.params = ParameterTuple(self.model.trainable_params())
            self.learning_rate = 1e-3

            def forward_fn(tokens, noise):
                image, image_embed = self.model(tokens, noise)
                return mint.mean(image * image) + mint.mean(image_embed * image_embed)

            self.grad_fn = ms.value_and_grad(forward_fn, None, self.params)

    def infer_step(self):
        self.model.set_train(False)
        image, image_embed = self.model(self.tokens, self.noise)
        return {"image": image, "image_embed": image_embed}

    def train_step(self):
        self.model.set_train(True)
        loss, grads = self.grad_fn(self.tokens, self.noise)
        for param, grad in zip(self.params, grads):
            param.set_data(param - self.learning_rate * grad)
        return loss
