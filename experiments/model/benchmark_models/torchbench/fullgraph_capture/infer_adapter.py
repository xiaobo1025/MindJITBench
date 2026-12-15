"""把 BenchmarkCase 转换为不包含状态切换的真实模型前向。"""

from __future__ import annotations

from typing import Any, Callable


# class_name -> (Cell 属性名, 输入属性名)
_CASE_LAYOUTS: dict[str, tuple[str, tuple[str, ...]]] = {
    "BertBenchmark": ("model", ("token_ids", "segment_ids")),
    "NanoGptBenchmark": ("model", ("tokens",)),
    "ModdedNanoGptBenchmark": ("model", ("tokens",)),
    "SimpleGptBenchmark": ("model", ("tokens",)),
    "SpeechTransformerBenchmark": ("model", ("features", "tokens")),
    "HfBertBenchmark": ("model", ("tokens",)),
    "HfDistilBertBenchmark": ("model", ("tokens",)),
    "HfRobertaBaseBenchmark": ("model", ("tokens",)),
    "HfGpt2Benchmark": ("model", ("tokens",)),
    "BertForMaskedLmBenchmark": ("model", ("tokens",)),
    "DistilBertForMaskedLmBenchmark": ("model", ("tokens",)),
    "AlexNetBenchmark": ("model", ("inputs",)),
    "DenseNet121Benchmark": ("model", ("inputs",)),
    "ResNet18Benchmark": ("model", ("inputs",)),
    "ResNet50Benchmark": ("model", ("inputs",)),
    "ResNet152Benchmark": ("model", ("inputs",)),
    "ResNext5032x4dBenchmark": ("model", ("inputs",)),
    "MobileNetV2Benchmark": ("model", ("inputs",)),
    "MobileNetV3LargeBenchmark": ("model", ("inputs",)),
    "MnasNet10Benchmark": ("model", ("inputs",)),
    "SqueezeNet11Benchmark": ("model", ("inputs",)),
    "ShuffleNetV2X10Benchmark": ("model", ("inputs",)),
    "TimmVisionTransformerBenchmark": ("model", ("inputs",)),
    "TimmEfficientNetBenchmark": ("model", ("inputs",)),
    "TimmNfNetBenchmark": ("model", ("inputs",)),
    "TimmRegNetBenchmark": ("model", ("inputs",)),
    "TimmResNeStBenchmark": ("model", ("inputs",)),
    "TimmVoVNetBenchmark": ("model", ("inputs",)),
    "DcganBenchmark": ("generator", ("noise",)),
    "DlrmBenchmark": ("model", ("dense", "sparse")),
    "FunctorchDpCifar10Benchmark": ("model", ("inputs",)),
    "LearningToPaintBenchmark": ("model", ("inputs",)),
    "OpacusCifar10Benchmark": ("model", ("inputs",)),
    "DeepRecommenderBenchmark": ("model", ("inputs",)),
    "EosBenchmark": ("model", ("inputs",)),
    "TkeBenchmark": ("model", ("inputs",)),
    "LennardJonesBenchmark": ("model", ("inputs",)),
    "BasicGnnGcnBenchmark": ("model", ("node_features", "edge_index")),
    "CycleGanBenchmark": ("gen_ab", ("real_a",)),
    "StarGanBenchmark": ("generator", ("image", "labels")),
    "PytorchUnetBenchmark": ("model", ("inputs",)),
    "TimmEfficientDetBenchmark": ("model", ("image",)),
    "MultiModalClipBenchmark": ("model", ("image", "tokens")),
    "VisionMaskRcnnBenchmark": ("model", ("image",)),
    "Vgg16Benchmark": ("model", ("inputs",)),
    "PhlippeResNetBenchmark": ("model", ("inputs",)),
    "PhlippeDenseNetBenchmark": ("model", ("inputs",)),
    "DistillGpt2Benchmark": ("model", ("tokens",)),
    "BertForQuestionAnsweringBenchmark": ("model", ("tokens",)),
    "DistilBertForQuestionAnsweringBenchmark": ("model", ("tokens",)),
    "Gpt2ForSequenceClassificationBenchmark": ("model", ("tokens",)),
    "CamemBertBenchmark": ("model", ("tokens",)),
    "T5SmallBenchmark": ("model", ("input_ids", "decoder_input_ids")),
    "T5BaseBenchmark": ("model", ("input_ids", "decoder_input_ids")),
    "BartBaseBenchmark": ("model", ("input_ids", "decoder_input_ids")),
    "BartLargeCnnBenchmark": ("model", ("input_ids", "decoder_input_ids")),
    "T5ForConditionalGenerationBenchmark": ("model", ("input_ids", "decoder_input_ids")),
    "BartForConditionalGenerationBenchmark": ("model", ("input_ids", "decoder_input_ids")),
    "BioGptBenchmark": ("model", ("input_ids", "attention_mask")),
    "Phi4MiniInstructBenchmark": (
        "model", ("input_ids", "attention_mask", "position_ids")
    ),
    "ConvMixer76832Benchmark": ("model", ("inputs",)),
    "MnasNet100Benchmark": ("model", ("inputs",)),
    "RegNetY002Benchmark": ("model", ("inputs",)),
    "ViTBasePatch16Benchmark": ("model", ("inputs",)),
    "DeiTBaseDistilledBenchmark": ("model", ("inputs",)),
    "DeiTTinyBenchmark": ("model", ("inputs",)),
    "RepVggA2Benchmark": ("model", ("inputs",)),
}


def _read_inputs(case: Any, names: tuple[str, ...]) -> tuple[Any, ...]:
    values: list[Any] = []
    for name in names:
        value = getattr(case, name)
        if name == "inputs" and isinstance(value, tuple):
            values.extend(value)
        else:
            values.append(value)
    return tuple(values)


def prepare_infer(case: Any) -> tuple[Callable[..., Any], tuple[Any, ...]]:
    """返回真实 ``construct`` 和输入，状态设置全部在 JIT 外完成。"""
    class_name = type(case).__name__
    try:
        cell_name, input_names = _CASE_LAYOUTS[class_name]
    except KeyError as exc:
        raise KeyError(f"尚未配置整图前向适配：{class_name}") from exc

    cell = getattr(case, cell_name)
    cell.set_train(False)
    inputs = _read_inputs(case, input_names)
    return cell.construct, inputs


def validate_layouts(model_specs: dict[str, Any]) -> None:
    missing = sorted(
        spec.class_name for spec in model_specs.values()
        if spec.class_name not in _CASE_LAYOUTS
    )
    if missing:
        raise RuntimeError("以下模型缺少整图前向适配：" + ", ".join(missing))
