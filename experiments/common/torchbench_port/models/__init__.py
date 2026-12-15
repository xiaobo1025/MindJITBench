from .bert import BertBenchmark
from .cbam_block import CbamBlockBenchmark
from .darts_cell import DartsCellBenchmark
from .dcgan import DcganBenchmark
from .deep_recommender import DeepRecommenderBenchmark
from .detection import TimmEfficientDetBenchmark, VisionMaskRcnnBenchmark
from .dlrm import DlrmBenchmark
from .eos import EosBenchmark
from .generative import CycleGanBenchmark, StarGanBenchmark
from .language import (
    ModdedNanoGptBenchmark,
    NanoGptBenchmark,
    SimpleGptBenchmark,
)
from .multimodal import Dalle2Benchmark, MultiModalClipBenchmark
from .parallel_encoder import ParallelEncoderBenchmark
from .rope import RopeBenchmark
from .segmentation import PytorchUnetBenchmark
from .senet_block import SENetBlockBenchmark
from .speech_transformer import SpeechTransformerBenchmark
from .tke import TkeBenchmark
from .vision import (
    AlexNetBenchmark,
    DenseNet121Benchmark,
    MnasNet10Benchmark,
    MobileNetV2Benchmark,
    MobileNetV3LargeBenchmark,
    ResNet18Benchmark,
    ResNet50Benchmark,
    ResNet152Benchmark,
    ResNext5032x4dBenchmark,
    ShuffleNetV2X10Benchmark,
    SqueezeNet11Benchmark,
    TimmEfficientNetBenchmark,
    TimmNfNetBenchmark,
    TimmRegNetBenchmark,
    TimmResNeStBenchmark,
    TimmVoVNetBenchmark,
    TimmVisionTransformerBenchmark,
)

CANONICAL_MODELS = (
    "eos",
    "speech_transformer",
    "dalle2",
    "multimodal_clip",
    "tke",
    "rope",
    "senet_block",
    "cbam_block",
    "darts_cell",
    "parallel_encoder",
    "deep_recommender",
    "vision_maskrcnn",
    "alexnet",
    "densenet121",
    "resnet18",
    "resnet50",
    "resnet152",
    "resnext50_32x4d",
    "mobilenet_v2",
    "mobilenet_v3_large",
    "mnasnet1_0",
    "squeezenet1_1",
    "shufflenet_v2_x1_0",
    "timm_vision_transformer",
    "timm_efficientnet",
    "timm_nfnet",
    "timm_regnet",
    "timm_resnest",
    "timm_vovnet",
    "dlrm",
    "timm_efficientdet",
    "pytorch_unet",
    "simple_gpt",
    "nanogpt",
    "modded_nanogpt",
    "bert",
    "dcgan",
)

REGISTRY = {
    "eos": EosBenchmark,
    "tke": TkeBenchmark,
    "rope": RopeBenchmark,
    "rotary_embedding": RopeBenchmark,
    "senet_block": SENetBlockBenchmark,
    "se_block": SENetBlockBenchmark,
    "cbam_block": CbamBlockBenchmark,
    "darts_cell": DartsCellBenchmark,
    "parallel_encoder": ParallelEncoderBenchmark,
    "speech_transformer": SpeechTransformerBenchmark,
    "st": SpeechTransformerBenchmark,
    "dalle2": Dalle2Benchmark,
    "dalle2_pytorch": Dalle2Benchmark,
    "multimodal_clip": MultiModalClipBenchmark,
    "torch_multimodal_clip": MultiModalClipBenchmark,
    "mmc": MultiModalClipBenchmark,
    "deep_recommender": DeepRecommenderBenchmark,
    "vision_maskrcnn": VisionMaskRcnnBenchmark,
    "maskrcnn": VisionMaskRcnnBenchmark,
    "vm": VisionMaskRcnnBenchmark,
    "alexnet": AlexNetBenchmark,
    "densenet121": DenseNet121Benchmark,
    "resnet18": ResNet18Benchmark,
    "resnet50": ResNet50Benchmark,
    "resnet152": ResNet152Benchmark,
    "resnext50_32x4d": ResNext5032x4dBenchmark,
    "mobilenet_v2": MobileNetV2Benchmark,
    "mobilenet_v3_large": MobileNetV3LargeBenchmark,
    "mnasnet1_0": MnasNet10Benchmark,
    "squeezenet1_1": SqueezeNet11Benchmark,
    "shufflenet_v2_x1_0": ShuffleNetV2X10Benchmark,
    "timm_vision_transformer": TimmVisionTransformerBenchmark,
    "vit": TimmVisionTransformerBenchmark,
    "timm_efficientnet": TimmEfficientNetBenchmark,
    "timm_nfnet": TimmNfNetBenchmark,
    "timm_regnet": TimmRegNetBenchmark,
    "timm_resnest": TimmResNeStBenchmark,
    "timm_vovnet": TimmVoVNetBenchmark,
    "pytorch_unet": PytorchUnetBenchmark,
    "unet": PytorchUnetBenchmark,
    "pytorch_CycleGAN_and_pix2pix": CycleGanBenchmark,
    "cyclegan": CycleGanBenchmark,
    "pix2pix": CycleGanBenchmark,
    "pytorch_stargan": StarGanBenchmark,
    "stargan": StarGanBenchmark,
    "simple_gpt": SimpleGptBenchmark,
    "nanogpt": NanoGptBenchmark,
    "modded_nanogpt": ModdedNanoGptBenchmark,
    "dcgan": DcganBenchmark,
    "bert": BertBenchmark,
    "dlrm": DlrmBenchmark,
    "timm_efficientdet": TimmEfficientDetBenchmark,
    "efficientdet": TimmEfficientDetBenchmark,
    "tefd": TimmEfficientDetBenchmark,
}

__all__ = ["CANONICAL_MODELS", "REGISTRY"]
