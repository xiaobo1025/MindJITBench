from common.torchbench_adapter import create_case

WORKLOAD_NAME = "timm_efficientnet"
SOURCE_MODEL = "vision"
SOURCE_CLASS = "TimmEfficientNetBenchmark"


def create_benchmark_case(mode="infer", seed=0, batch_size=None):
    del seed
    return create_case(SOURCE_MODEL, SOURCE_CLASS, mode, batch_size)
