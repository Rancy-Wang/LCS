"""Same-card isolated Gate3 / final matrix; paired parity and raw idle evidence."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from bench_ouro_2k import ROOT, dump, first_difference, git_state, gpu_snapshot, idle_ok
from gpu_guard import run_monitored

HYBRIDS=['lcsh-dflash-fixed','lcsh-dflash-cost','lcsh-dspark-fixed','lcsh-dspark-cost']
METRICS=['official_decode_tok_s','fully_drained_e2e_tok_s','t_prefill','t_decode',
         'ms_per_cycle','emit_per_row','gamma_outer','avg_k_b','accept_rate',
         'accept_head','accept_tail','reuse_rate','avg_verify_len']


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=['gate3','final'])
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--gpu',type=int,default=3)
    p.add_argument('--uuid',default='GPU-5c246b45-e69d-f105-7e30-c7a2d2b4f4c8')
    p.add_argument('--idle-memory-mib',type=int,default=4)
    p.add_argument('--batches',default='1,2,4,8,16')
    p.add_argument('--dets',default='1,0')
    p.add_argument('--methods',default='')
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--profile',action='store_true')
    p.add_argument('--cycle-trace',action='store_true')
    p.add_argument('--quality-gate',action='store_true')
    p.add_argument('--dflash2-base',default='/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2')
    a=p.parse_args();assert a.repeats>=2
    state=git_state(ROOT);assert state['branch']=='test' and not state['status'],state
    if a.output.resolve().is_relative_to(ROOT.resolve()):
        p.error('Raw benchmark output must be outside the Git checkout')
    if a.output.exists() and any(a.output.iterdir()):
        p.error('Output directory is not empty; preserve it and use a fresh path for the affected batch/card')
    a.output.mkdir(parents=True,exist_ok=True)
    methods=(['lcs-plain']+HYBRIDS if a.phase=='gate3' else ['fg-plain','fg-fixed','fg-cost','lcs-plain','lcs']+HYBRIDS)
    if a.methods:methods=a.methods.split(',')
    ledger=[];rows=[]
    for det in map(int,a.dets.split(',')):
      for B in map(int,a.batches.split(',')):
        cells={}
        for method in methods:
            if method=='fg-cost' and B==1:
                rows.append(dict(method=method,B=B,DET=det,status='N/A official B1 cost'));continue
            name=f'{method}-b{B}-det{det}';dest=a.output/(name+'.json')
            before=gpu_snapshot(a.gpu)
            assert a.uuid in before['gpu'] and idle_ok(before,a.idle_memory_mib),before
            cmd=[sys.executable,str(ROOT/'benchmarks/bench_ouro_2k.py'),'worker','--method',method,
                 '--batch',str(B),'--det',str(det),'--gpu',str(a.gpu),'--repeats',str(a.repeats),'--output',str(dest),
                 '--dflash2-base',a.dflash2_base]
            if det==0:cmd+=['--diagnostics']
            if a.cycle_trace:cmd+=['--cycle-trace']
            if a.profile and det==0:cmd+=['--profile']
            e=dict(name=name,before=before,command=cmd);ledger.append(e)
            dump(a.output/'launcher.json',dict(git=state,entries=ledger))
            print('START',name,flush=True)
            def started(pid):
                e['pid']=pid
                dump(a.output/'launcher.json',dict(git=state,entries=ledger))
            with dest.with_suffix('.log').open('w') as log:
                # The worker sets sys.dont_write_bytecode before importing any
                # reference package. Never terminate a PID returned by NVML.
                outcome=run_monitored(cmd,log,a.gpu,on_start=started)
            e.update(outcome)
            for _ in range(15):
                after=gpu_snapshot(a.gpu)
                if idle_ok(after,a.idle_memory_mib):break
                time.sleep(1)
            e['after']=after;dump(a.output/'launcher.json',dict(git=state,entries=ledger))
            print('END',name,e['returncode'],after['memory_used_mib'],flush=True)
            if e['returncode'] or e['external'] or e['monitor_error'] or not idle_ok(after,a.idle_memory_mib):
                raise SystemExit(e['returncode'] or 2)
            cells[method]=json.loads(dest.read_text())
        for method,cell in cells.items():
            ref=cells.get('fg-plain' if method.startswith('fg-') else 'lcs-plain')
            assert ref is not None,'Include paired plain in --methods'
            diff=first_difference(cell['repeats'][0]['outs'],ref['repeats'][0]['outs'])
            row=dict(method=method,B=B,DET=det,status='complete',parity=diff is None,first_difference=diff,
                     raw=str(a.output/f'{method}-b{B}-det{det}.json'),graph_ms=cell.get('graph_ms'))
            row.update(host=before['host'],gpu=a.gpu,uuid=a.uuid,git=cell['git']['head'])
            for k in METRICS:
                values=[r[k] for r in cell['repeats'] if r.get(k) is not None]
                row[k]=statistics.median(values) if values else None
            row['speedup']=row['official_decode_tok_s']/statistics.median(r['official_decode_tok_s'] for r in ref['repeats'])
            if diff and det==0:
                for key,d in [('candidate',cell),('plain',ref)]:
                    row[key+'_logits']=next((x for x in d['diagnostics'] if x['row']==diff['row'] and x['output_position']==diff['output_position']),None)
            rows.append(row)
            print(json.dumps(row),flush=True)
        dump(a.output/'matrix-summary.json',dict(git=state,uuid=a.uuid,rows=rows))
        fields=['method','B','DET','status','host','gpu','uuid','git','parity',*METRICS,
                'speedup','graph_ms','first_difference','raw']
        with (a.output/'MATRIX_OURO_2K.csv').open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
            for row in rows:
                record={k:row.get(k) for k in fields}
                if record['first_difference'] is not None:
                    record['first_difference']=json.dumps(record['first_difference'])
                writer.writerow(record)
        if det==1 and any(r.get('parity') is False for r in rows):raise SystemExit(3)
        if a.quality_gate and det==1:
            quality=[r for r in rows if r['B']==B and r['DET']==det and r['method'].startswith('lcsh-')]
            threshold={1:5.2,4:4.1,8:4.1}.get(B)
            if threshold is not None and any(r['emit_per_row']<threshold for r in quality):
                print('QUALITY_GATE_FAIL',B,threshold,flush=True);raise SystemExit(4)



if __name__=='__main__':main()
