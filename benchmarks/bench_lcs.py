"""Gate 2: isolated per-B DET1/DET0 LCS vs matching AR, raw profile outside Git."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from bench_ouro_2k import ROOT, command, dump, first_difference, git_state, gpu_snapshot, idle_ok


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--batches',default='1,2,4,8,16')
    p.add_argument('--gpu',type=int,default=6)
    p.add_argument('--idle-memory-mib',type=int,default=0)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--dets',default='1,0')
    a=p.parse_args()
    assert a.repeats>=2
    state=git_state(ROOT)
    assert state['branch']=='test' and not state['status'],state
    a.output.mkdir(parents=True,exist_ok=True)
    ledger=[]; results=[]
    for det in map(int,a.dets.split(',')):
        for B in map(int,a.batches.split(',')):
            pair=[]
            for method in ['lcs-plain','lcs']:
                name=f'{method}-b{B}-det{det}'
                before=gpu_snapshot(a.gpu)
                assert idle_ok(before,a.idle_memory_mib),before
                dest=a.output/(name+'.json')
                cmd=[sys.executable,str(ROOT/'benchmarks/bench_ouro_2k.py'),'worker','--method',method,
                     '--batch',str(B),'--det',str(det),'--gpu',str(a.gpu),
                     '--repeats',str(a.repeats),'--output',str(dest)]
                if a.profile and det==0:cmd+=['--profile']
                if det==0:cmd+=['--diagnostics']
                entry=dict(name=name,before=before,command=cmd)
                ledger.append(entry);dump(a.output/'launcher.json',dict(git=state,entries=ledger))
                print('START',name,flush=True)
                with (a.output/(name+'.log')).open('w') as log:
                    proc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,
                                        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'))
                entry['returncode']=proc.returncode
                for _ in range(10):
                    after=gpu_snapshot(a.gpu)
                    if idle_ok(after,a.idle_memory_mib):break
                    time.sleep(1)
                entry['after']=after;dump(a.output/'launcher.json',dict(git=state,entries=ledger))
                print('END',name,proc.returncode,after['memory_used_mib'],flush=True)
                if proc.returncode or not idle_ok(after,a.idle_memory_mib):raise SystemExit(proc.returncode or 2)
                pair.append(json.loads(dest.read_text()))
            ar,lc=pair
            diff=first_difference(lc['repeats'][0]['outs'],ar['repeats'][0]['outs'])
            med=lambda d,k:statistics.median(r[k] for r in d['repeats'])
            row=dict(B=B,DET=det,parity=diff is None,first_difference=diff,
                     ar_tok_s=med(ar,'official_decode_tok_s'),lcs_tok_s=med(lc,'official_decode_tok_s'),
                     speedup=med(lc,'official_decode_tok_s')/med(ar,'official_decode_tok_s'),
                     ar_cycle_ms=med(ar,'ms_per_cycle'),lcs_cycle_ms=med(lc,'ms_per_cycle'),
                     emit_per_row=med(lc,'emit_per_row'),gamma_outer=med(lc,'gamma_outer'),
                     accept_rate=med(lc,'accept_rate'))
            if diff is not None and det==0:
                for name, cell in [('ar',ar),('lcs',lc)]:
                    row[name+'_first_difference_logits']=next((d for d in cell['diagnostics']
                        if d['row']==diff['row'] and d['output_position']==diff['output_position']),None)
            results.append(row);dump(a.output/'gate2-summary.json',dict(rows=results))
            print(json.dumps(row),flush=True)
            if det==1 and diff is not None:raise SystemExit(3)


if __name__=='__main__':main()
