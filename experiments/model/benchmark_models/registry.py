"""Unified registry for TorchBench, HuggingFace, and TIMM suites."""
from __future__ import annotations

from dataclasses import dataclass
import importlib

from benchmark_models.torchbench.models.registry import (
    MODELS as TORCHBENCH_MODELS,
    create_registered_case,
)


@dataclass(frozen=True)
class ModelSpec:
    module: str
    class_name: str
    suite: str
    source_name: str


MODELS = {
    **{
        f"torchbench/{name}": ModelSpec(spec.module, spec.class_name, "torchbench", name)
        for name, spec in TORCHBENCH_MODELS.items()
    },
    "huggingface/BertForQuestionAnswering": ModelSpec(
        "benchmark_models.huggingface.paper_cases", "BertForQuestionAnsweringBenchmark",
        "huggingface", "BertForQuestionAnswering"),
    "huggingface/DistilBertForQuestionAnswering": ModelSpec(
        "benchmark_models.huggingface.paper_cases", "DistilBertForQuestionAnsweringBenchmark",
        "huggingface", "DistilBertForQuestionAnswering"),
    "huggingface/GPT2ForSequenceClassification": ModelSpec(
        "benchmark_models.huggingface.paper_cases", "Gpt2ForSequenceClassificationBenchmark",
        "huggingface", "GPT2ForSequenceClassification"),
    "huggingface/CamemBert": ModelSpec(
        "benchmark_models.huggingface.paper_cases", "CamemBertBenchmark",
        "huggingface", "CamemBert"),
    "huggingface/T5ForConditionalGeneration": ModelSpec(
        "benchmark_models.huggingface.paper_cases", "T5ForConditionalGenerationBenchmark",
        "huggingface", "T5ForConditionalGeneration"),
    "huggingface/BartForConditionalGeneration": ModelSpec(
        "benchmark_models.huggingface.paper_cases", "BartForConditionalGenerationBenchmark",
        "huggingface", "BartForConditionalGeneration"),
    "huggingface/BertForMaskedLM": ModelSpec(
        "benchmark_models.huggingface.models", "BertForMaskedLmBenchmark",
        "huggingface", "BertForMaskedLM"),
    "huggingface/t5-small": ModelSpec(
        "benchmark_models.huggingface.seq2seq_cases", "T5SmallBenchmark",
        "huggingface", "t5-small"),
    "huggingface/t5-base": ModelSpec(
        "benchmark_models.huggingface.seq2seq_cases", "T5BaseBenchmark",
        "huggingface", "t5-base"),
    "huggingface/bart-base": ModelSpec(
        "benchmark_models.huggingface.seq2seq_cases", "BartBaseBenchmark",
        "huggingface", "bart-base"),
    "huggingface/bart-large-cnn": ModelSpec(
        "benchmark_models.huggingface.seq2seq_cases", "BartLargeCnnBenchmark",
        "huggingface", "bart-large-cnn"),
    "huggingface/DistillGPT2": ModelSpec(
        "benchmark_models.huggingface.models", "DistillGpt2Benchmark",
        "huggingface", "DistillGPT2"),
    "huggingface/DistilBertForMaskedLM": ModelSpec(
        "benchmark_models.huggingface.models", "DistilBertForMaskedLmBenchmark",
        "huggingface", "DistilBertForMaskedLM"),
    "huggingface/biogpt": ModelSpec(
        "benchmark_models.huggingface.graphmend_cases", "BioGptBenchmark",
        "huggingface", "microsoft/biogpt"),
    "huggingface/Phi-4-mini-instruct": ModelSpec(
        "benchmark_models.huggingface.graphmend_cases", "Phi4MiniInstructBenchmark",
        "huggingface", "microsoft/Phi-4-mini-instruct"),
    "timm/convmixer_768_32": ModelSpec(
        "benchmark_models.timm.paper_models", "ConvMixer76832Benchmark",
        "timm", "convmixer_768_32"),
    "timm/mnasnet_100": ModelSpec(
        "benchmark_models.timm.paper_models", "MnasNet100Benchmark",
        "timm", "mnasnet_100"),
    "timm/regnety_002": ModelSpec(
        "benchmark_models.timm.paper_models", "RegNetY002Benchmark",
        "timm", "regnety_002"),
    "timm/vit_base_patch16_224": ModelSpec(
        "benchmark_models.timm.paper_models", "ViTBasePatch16Benchmark",
        "timm", "vit_base_patch16_224"),
    "timm/deit_tiny_patch16_224.fb_in1k": ModelSpec(
        "benchmark_models.timm.models", "DeiTTinyBenchmark",
        "timm", "deit_tiny_patch16_224.fb_in1k"),
    "timm/deit_base_distilled_patch16_224": ModelSpec(
        "benchmark_models.timm.models", "DeiTBaseDistilledBenchmark",
        "timm", "deit_base_distilled_patch16_224"),
    "timm/mobilenetv2_100": ModelSpec(
        "benchmark_models.timm.models", "MobileNetV2Benchmark",
        "timm", "mobilenetv2_100"),
    "timm/repvgg_a2": ModelSpec(
        "benchmark_models.timm.models", "RepVggA2Benchmark",
        "timm", "repvgg_a2"),
}


def create_case(name, mode="infer", batch_size=None):
    try:
        spec = MODELS[name]
    except KeyError as exc:
        raise KeyError(f"未知模型 {name!r}，可选：{', '.join(sorted(MODELS))}") from exc
    if spec.suite == "torchbench":
        return create_registered_case(spec.source_name, mode, batch_size)
    cls = getattr(importlib.import_module(spec.module), spec.class_name)
    return cls(mode=mode, batch_size=batch_size)
