"""Registry of TorchBench workloads ported to MindSpore 2.8."""

from __future__ import annotations

from dataclasses import dataclass
import importlib


@dataclass(frozen=True)
class ModelSpec:
    module: str
    class_name: str
    category: str
    status: str = "ready"


MODELS: dict[str, ModelSpec] = {
    # Language and speech
    "BERT_pytorch": ModelSpec("bert", "BertBenchmark", "language"),
    "nanogpt": ModelSpec("language", "NanoGptBenchmark", "language"),
    "modded_nanogpt": ModelSpec("language", "ModdedNanoGptBenchmark", "language"),
    "simple_gpt": ModelSpec("language", "SimpleGptBenchmark", "language"),
    "speech_transformer": ModelSpec("speech_transformer", "SpeechTransformerBenchmark", "speech"),
    "hf_Bert": ModelSpec("benchmark_models.torchbench.models.hf_full_models", "HfBertBenchmark", "language"),
    "hf_DistilBert": ModelSpec("benchmark_models.torchbench.models.hf_full_models", "HfDistilBertBenchmark", "language"),
    "hf_Roberta_base": ModelSpec("benchmark_models.torchbench.models.hf_full_models", "HfRobertaBaseBenchmark", "language"),
    "hf_GPT2": ModelSpec("benchmark_models.torchbench.models.hf_full_models", "HfGpt2Benchmark", "language"),
    # TorchVision and timm
    "alexnet": ModelSpec("vision", "AlexNetBenchmark", "vision"),
    "densenet121": ModelSpec("vision", "DenseNet121Benchmark", "vision"),
    "mnasnet1_0": ModelSpec("vision", "MnasNet10Benchmark", "vision"),
    "mobilenet_v2": ModelSpec("vision", "MobileNetV2Benchmark", "vision"),
    "mobilenet_v3_large": ModelSpec("vision", "MobileNetV3LargeBenchmark", "vision"),
    "resnet18": ModelSpec("vision", "ResNet18Benchmark", "vision"),
    "resnet50": ModelSpec("vision", "ResNet50Benchmark", "vision"),
    "resnet152": ModelSpec("vision", "ResNet152Benchmark", "vision"),
    "resnext50_32x4d": ModelSpec("vision", "ResNext5032x4dBenchmark", "vision"),
    "shufflenet_v2_x1_0": ModelSpec("vision", "ShuffleNetV2X10Benchmark", "vision"),
    "squeezenet1_1": ModelSpec("vision", "SqueezeNet11Benchmark", "vision"),
    "timm_efficientnet": ModelSpec("vision", "TimmEfficientNetBenchmark", "vision"),
    "timm_nfnet": ModelSpec("vision", "TimmNfNetBenchmark", "vision"),
    "timm_regnet": ModelSpec("vision", "TimmRegNetBenchmark", "vision"),
    "timm_resnest": ModelSpec("vision", "TimmResNeStBenchmark", "vision"),
    "timm_vision_transformer": ModelSpec("vision", "TimmVisionTransformerBenchmark", "vision"),
    "timm_vovnet": ModelSpec("vision", "TimmVoVNetBenchmark", "vision"),
    # Detection, segmentation, generation, recommendation, and scientific models
    "dcgan": ModelSpec("dcgan", "DcganBenchmark", "generation"),
    "dlrm": ModelSpec("dlrm", "DlrmBenchmark", "recommendation"),
    "functorch_dp_cifar10": ModelSpec("benchmark_models.torchbench.models.compiler_paper_models", "FunctorchDpCifar10Benchmark", "vision"),
    "LearningToPaint": ModelSpec("benchmark_models.torchbench.models.compiler_paper_models", "LearningToPaintBenchmark", "reinforcement_learning"),
    "opacus_cifar10": ModelSpec("benchmark_models.torchbench.models.compiler_paper_models", "OpacusCifar10Benchmark", "vision"),
    "nvidia_deeprecommender": ModelSpec("deep_recommender", "DeepRecommenderBenchmark", "recommendation"),
    "pyhpc_equation_of_state": ModelSpec("eos", "EosBenchmark", "scientific"),
    "pyhpc_turbulent_kinetic_energy": ModelSpec("tke", "TkeBenchmark", "scientific"),
    "lennard_jones": ModelSpec("benchmark_models.torchbench.models.ported_full_models", "LennardJonesBenchmark", "scientific"),
    "basic_gnn_gcn": ModelSpec("benchmark_models.torchbench.models.compiler_paper_models", "BasicGnnGcnBenchmark", "gnn"),
    "pytorch_CycleGAN_and_pix2pix": ModelSpec("generative", "CycleGanBenchmark", "generation"),
    "pytorch_stargan": ModelSpec("generative", "StarGanBenchmark", "generation"),
    "pytorch_unet": ModelSpec("segmentation", "PytorchUnetBenchmark", "segmentation"),
    "timm_efficientdet": ModelSpec("detection", "TimmEfficientDetBenchmark", "detection"),
    "torch_multimodal_clip": ModelSpec("multimodal", "MultiModalClipBenchmark", "multimodal"),
    "vision_maskrcnn": ModelSpec("detection", "VisionMaskRcnnBenchmark", "detection"),
    "vgg16": ModelSpec("benchmark_models.torchbench.models.additional", "Vgg16Benchmark", "vision"),
    "phlippe_resnet": ModelSpec("benchmark_models.torchbench.models.ported_full_models", "PhlippeResNetBenchmark", "vision"),
    "phlippe_densenet": ModelSpec("benchmark_models.torchbench.models.ported_full_models", "PhlippeDenseNetBenchmark", "vision"),
}


def get_model_spec(name: str) -> ModelSpec:
    try:
        return MODELS[name]
    except KeyError as exc:
        choices = ", ".join(sorted(MODELS))
        raise KeyError(f"Unknown model {name!r}. Available models: {choices}") from exc


def create_registered_case(name: str, mode: str = "infer", batch_size: int | None = None):
    spec = get_model_spec(name)
    module_name = spec.module if "." in spec.module else f"common.torchbench_port.models.{spec.module}"
    case_class = getattr(importlib.import_module(module_name), spec.class_name)
    return case_class(mode=mode, batch_size=batch_size)
