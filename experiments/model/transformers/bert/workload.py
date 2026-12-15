from common.torchbench_adapter import create_case

WORKLOAD_NAME = "bert"
SOURCE_MODEL = "bert"
SOURCE_CLASS = "BertBenchmark"


def create_benchmark_case(mode="infer", seed=0, batch_size=None):
    del seed
    return create_case(SOURCE_MODEL, SOURCE_CLASS, mode, batch_size)
