#!/usr/bin/env python3
"""huggingface suite 串行运行 AST/Bytecode/Trace fullgraph 捕获。"""
from __future__ import annotations
import argparse,csv,json,os,subprocess,sys
from datetime import datetime
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
SUITE="huggingface"; EXP=Path(__file__).resolve().parent
FIELDS=("model","mode","capture_mode","jit_level","dynamic","fullgraph","backend","status","returncode","timed_out","elapsed_seconds","log")
def main():
 p=argparse.ArgumentParser(); p.add_argument("--models",nargs="+",default=["all"]); p.add_argument("--capture-modes",nargs="+",choices=("ast","bytecode","trace"),default=["ast","bytecode","trace"]); p.add_argument("--fullgraph",choices=("true","false"),default="true"); p.add_argument("--mode",choices=("infer","train"),default="infer"); p.add_argument("--batch-size",type=int,default=0); p.add_argument("--device-target",default="Ascend"); p.add_argument("--device-id",type=int,default=0); p.add_argument("--seed",type=int,default=0); p.add_argument("--repeat",type=int,default=3); p.add_argument("--timeout",type=int,default=900); p.add_argument("--out-root",type=Path,default=EXP/"results"); p.add_argument("--run-name",default=""); a=p.parse_args()
 from benchmark_models.registry import MODELS
 suite={k:v for k,v in MODELS.items() if k.startswith(SUITE+"/")}
 if a.models==["all"]: models=sorted(suite)
 else:
  models=[x if "/" in x else SUITE+"/"+x for x in a.models]; bad=sorted(set(models)-set(suite))
  if bad: raise SystemExit("未知模型："+", ".join(bad))
 name=a.run_name or datetime.now().strftime("%Y%m%d_%H%M%S"); out=a.out_root.resolve()/name; logs=out/"logs"; logs.mkdir(parents=True,exist_ok=False)
 (out/"metadata.json").write_text(json.dumps({"suite":SUITE,"mode":a.mode,"models":models,"capture_modes":a.capture_modes,"fullgraph":a.fullgraph=="true","jit_defaults":{"jit_level":"O0","dynamic":0,"fullgraph":a.fullgraph=="true","backend":"ms_backend"},"device_target":a.device_target,"device_id":a.device_id,"repeat":a.repeat,"timeout":a.timeout},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
 rows=[]
 for i,model in enumerate(models):
  for cm in a.capture_modes:
   print(f"[{i*len(a.capture_modes)+a.capture_modes.index(cm)+1}/{len(models)*len(a.capture_modes)}] model={model} capture_mode={cm}",flush=True)
   cmd=[sys.executable,str(EXP/"run_one.py"),"--model",model,"--capture-mode",cm,"--fullgraph",a.fullgraph,"--mode",a.mode,"--batch-size",str(a.batch_size),"--device-target",a.device_target,"--device-id",str(a.device_id),"--seed",str(a.seed),"--repeat",str(a.repeat)]
   log=logs/(model.replace("/","__")+"__"+cm+".log"); timed=False
   try:
    r=subprocess.run(cmd,env=os.environ.copy(),text=True,capture_output=True,timeout=a.timeout,check=False); rc=r.returncode; so,se=r.stdout,r.stderr
   except subprocess.TimeoutExpired as e:
    timed=True; rc=-1; so=e.stdout or ""; se=e.stderr or ""; so=so.decode(errors="replace") if isinstance(so,bytes) else so; se=se.decode(errors="replace") if isinstance(se,bytes) else se
   log.write_text("$ "+" ".join(cmd)+"\n\n[stdout]\n"+so+"\n[stderr]\n"+se,encoding="utf-8")
   payload={}; marker="FULLGRAPH_RESULT="
   for line in reversed(so.splitlines()):
    marker_index=line.find(marker)
    if marker_index >= 0:
     payload=json.loads(line[marker_index+len(marker):]); break
   ok=rc==0 and not timed and payload.get("fullgraph_passed") is True
   rows.append({"model":model,"mode":a.mode,"capture_mode":cm,"jit_level":"O0","dynamic":0,"fullgraph":a.fullgraph=="true","backend":"ms_backend","status":"PASS" if ok else "FAIL","returncode":rc,"timed_out":timed,"elapsed_seconds":payload.get("elapsed_seconds",""),"log":str(log.relative_to(out))})
   with (out/"summary.csv").open("w",newline="",encoding="utf-8") as f: w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
 print(f"完成：PASS={sum(x['status']=='PASS' for x in rows)}, FAIL={sum(x['status']=='FAIL' for x in rows)}, summary={out/'summary.csv'}")
if __name__=="__main__": main()
