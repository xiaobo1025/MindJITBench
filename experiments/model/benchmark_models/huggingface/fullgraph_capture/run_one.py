#!/usr/bin/env python3
"""huggingface suite 单模型 AST/Bytecode/Trace fullgraph 捕获。"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
SUITE="huggingface"
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",required=True,help="模型名，可带或不带 huggingface/ 前缀")
    p.add_argument("--capture-mode",required=True,choices=("ast","bytecode","trace"))
    p.add_argument("--fullgraph",choices=("true","false"),default="true")
    p.add_argument("--mode",choices=("infer","train"),default="infer")
    p.add_argument("--batch-size",type=int,default=0)
    p.add_argument("--device-target",default="Ascend"); p.add_argument("--device-id",type=int,default=0)
    p.add_argument("--seed",type=int,default=0); p.add_argument("--repeat",type=int,default=3)
    a=p.parse_args(); fullgraph=a.fullgraph=="true"; import mindspore as ms
    from benchmark_models.registry import MODELS, create_case
    from benchmark_models.torchbench.fullgraph_capture.infer_adapter import prepare_infer
    name=a.model if "/" in a.model else SUITE+"/"+a.model
    if name not in MODELS: raise SystemExit("未知模型："+name)
    ms.set_seed(a.seed); ms.set_context(mode=ms.PYNATIVE_MODE,device_target=a.device_target,device_id=a.device_id)
    case=create_case(name,a.mode,a.batch_size or None)
    if a.mode != "infer": raise SystemExit("当前 fullgraph suite 脚本只支持 infer；train 入口请单模型另行适配")
    forward,inputs=prepare_infer(case)
    compiled=ms.jit(capture_mode=a.capture_mode,jit_level="O0",dynamic=0,fullgraph=fullgraph,backend="ms_backend")(forward)
    start=time.perf_counter(); out=None
    for _ in range(a.repeat):
        out=compiled(*inputs)
        if hasattr(ms.runtime,"synchronize"): ms.runtime.synchronize()
    def summary(x):
        if hasattr(x,"shape") and hasattr(x,"dtype"): return {"shape":list(x.shape),"dtype":str(x.dtype)}
        if isinstance(x,(tuple,list)): return [summary(v) for v in x]
        return type(x).__name__
    print("FULLGRAPH_RESULT="+json.dumps({"model":name,"mode":a.mode,"capture_mode":a.capture_mode,"jit_level":"O0","dynamic":0,"fullgraph":fullgraph,"backend":"ms_backend","batch_size":case.batch_size,"repeat":a.repeat,"elapsed_seconds":time.perf_counter()-start,"output":summary(out),"fullgraph_passed":True},ensure_ascii=False,sort_keys=True))
if __name__=="__main__": main()
