from common.torchbench_adapter import create_case

WORKLOAD_NAME = "dalle2"
SOURCE_MODEL = "multimodal"
SOURCE_CLASS = "Dalle2Benchmark"


def create_benchmark_case(mode="infer", seed=0, batch_size=None):
    del seed
    return create_case(SOURCE_MODEL, SOURCE_CLASS, mode, batch_size)
