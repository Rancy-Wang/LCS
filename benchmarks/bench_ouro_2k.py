"""Isolated, sequential, same-GPU benchmark workers; no GPU import in launcher."""
import argparse
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FG_SHA = '351b77a66f18b7e0bd1eee1c651e49345e34fe04'
FIXTURE_SHA = '47df8be5bd52db10f68483980e22019a989fe32a9d260bc726e05ef790c0ec40'
HISTORICAL = {1: 51.0, 2: 91.5, 4: 154.5, 8: 237.1, 16: 325.2}
ENV = dict(SHARE='0', FP32P='1', FUSED='1', PIPE='1', PREFILL='eager',
           PREFIX='0', GEMM='triton', EXACT1='1', CALIB='0', GEMM_TMAX='64')


def command(*args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True).strip()


def git_state(root):
    return dict(head=command('git', 'rev-parse', 'HEAD', cwd=root),
                branch=command('git', 'branch', '--show-current', cwd=root),
                status=command('git', 'status', '--porcelain', cwd=root),
                remote=command('git', 'remote', '-v', cwd=root))


def gpu_snapshot(gpu):
    return dict(time=time.time(), host=command('hostname'),
                gpu=command('nvidia-smi', '-i', str(gpu),
                            '--query-gpu=index,uuid,name,memory.used,memory.total,utilization.gpu,clocks.sm,temperature.gpu,power.draw', '--format=csv'),
                memory_used_mib=int(command('nvidia-smi', '-i', str(gpu), '--query-gpu=memory.used', '--format=csv,noheader,nounits')),
                utilization=int(command('nvidia-smi', '-i', str(gpu), '--query-gpu=utilization.gpu', '--format=csv,noheader,nounits')),
                selected_compute_apps=command('nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid', '--format=csv,noheader,nounits'),
                processes=command('nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory', '--format=csv'),
                memory=command('free', '-h'), ports=command('ss', '-ltn'))


def idle_ok(snapshot, limit=0):
    return snapshot['memory_used_mib'] <= limit and snapshot['utilization'] == 0 and not snapshot['selected_compute_apps']


def dump(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + '\n')


def first_difference(a, b):
    for row, (x, y) in enumerate(zip(a, b)):
        for pos, (xx, yy) in enumerate(zip(x, y)):
            if xx != yy:
                return dict(row=row, output_position=pos, candidate=xx, reference=yy)
        if len(x) != len(y):
            return dict(row=row, lengths=[len(x), len(y)])
    if len(a) != len(b):
        return dict(batch_sizes=[len(a), len(b)])
    return None


def worker(args):
    os.environ.update(ENV, DET=str(args.det))
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    # Keep shared references clean (including bytecode).
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(ROOT))
    if args.method.startswith('fg-'):
        sys.path.insert(0, args.fg_root)
        package = 'floodgates'
        assert git_state(args.fg_root)['head'] == FG_SHA
    else:
        package = 'lcs'
    state = git_state(ROOT)
    assert state['branch'] == 'test', state
    assert not state['status'], state
    raw = Path(args.fixture).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FIXTURE_SHA
    fixture = json.loads(raw)
    ids = fixture['input_ids']['2048']
    prompts = [ids[i % len(ids)] for i in range(args.batch)]
    assert all(len(p) == 2048 for p in prompts)
    import torch
    import triton
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    fg = importlib.import_module(package + '.engines.fused_gemm')
    fg.EXACT_ROUND = 1  # EXACT1 is a benchmark convention, not read by upstream.
    model_module = importlib.import_module(package + '.models.ouro_min')
    engine_module = importlib.import_module(package + '.engines.engine_batch')
    meta = dict(method=args.method, B=args.batch, DET=args.det, git=state,
                source_file=engine_module.__file__, model_file=model_module.__file__,
                python=sys.executable, torch=torch.__version__, triton=triton.__version__,
                env={k: os.environ[k] for k in (*ENV, 'DET', 'CUDA_VISIBLE_DEVICES')},
                fixture_sha256=FIXTURE_SHA, fixture=fixture, prompts=prompts,
                max_new_tokens=128, ignore_eos=True, greedy=True, tmax=args.tmax,
                GPU=torch.cuda.get_device_name(), phase='loading', repeats=[])
    dump(args.output, meta)
    model = model_module.OuroMin(args.model)
    assert model.R == 4 and model.L == 48 and model.dtype == torch.bfloat16
    meta['model_config'] = model.c
    single = args.method == 'fg-single-plain'
    hybrid = args.method.startswith('lcsh-')
    mode = 'cost' if args.method.endswith('-cost') else 'fixed' if args.method.endswith('-fixed') or args.method == 'lcs' else 'plain'
    if single:
        assert args.batch == 1 and args.det == 0
        em = importlib.import_module(package + '.engines.engine')
        eng = em.Engine(model, tmax=args.tmax)
        eng.warmup(2048 + 128 + 32)
    else:
        if hybrid:
            from lcs.models.dflash import DFlashWeights
            from lcs.engines.lcsh_engine import LCSHEngine
            if 'dflash2' in args.method:
                weights = DFlashWeights.load(args.dflash2_base, 'dflash2', None, model.device)
            elif 'dspark' in args.method:
                weights = DFlashWeights.load(args.dflash_base, 'dspark', args.dspark_checkpoint, model.device)
            else:
                weights = DFlashWeights.load(args.dflash_base, 'dflash', None, model.device)
            meta['drafter'] = weights.provenance
            eng = LCSHEngine(model, weights, B=args.batch, tmax=args.tmax)
        elif args.method == 'lcs':
            from lcs.engines.lcs_engine import LCSEngine
            eng = LCSEngine(model, B=args.batch, tmax=args.tmax)
        elif args.method in ('fg-fixed','fg-cost'):
            assert args.method != 'fg-cost' or args.batch > 1, 'Official B1 cost is reported N/A'
            from floodgates.drafters.drafter import LoopFlowDrafter
            root = Path(args.fg_root)/'runs/floodgates-Ouro-2.6B-Thinking'
            a = json.loads((root/'args.json').read_text())
            dr = LoopFlowDrafter(model, k=a['k'], rank=a['rank'], kappa=a['kappa'],
                use_state=not a['no_state'], use_noise=not a['no_noise'], flowmap=a.get('flowmap',False),
                shift=a.get('shift',False), feedback=a.get('feedback',False))
            missing, unexpected = dr.load_state_dict(torch.load(root/'drafter.pt', map_location=model.device, weights_only=True), strict=False)
            assert not unexpected and all(n.startswith('ouro.') or n=='draft_emb' for n in missing)
            dr.eval().requires_grad_(False)
            eng = engine_module.BatchEngine(model, dr, B=args.batch, tmax=args.tmax)
            meta['drafter'] = dict(path=str(root), args=a)
        else:
            eng = engine_module.BatchEngine(model, B=args.batch, tmax=args.tmax)
        if args.diagnostics:
            original_lm = eng._lm
            probes = {}
            def probe_lm(x):
                result = original_lm(x)
                eng.probe_logits = result
                probes[x.shape[0]] = result
                return result
            eng._lm = probe_lm
        eng.prepare(args.batch, ['plain',mode] if mode!='plain' else ['plain'], Lcal=2048)
        meta['cost_model_ms'] = eng.cost
    meta['phase'] = 'prepared'
    dump(args.output, meta)

    def run(max_new):
        torch.cuda.synchronize()
        start = time.perf_counter()
        if single:
            out, td = eng.generate_plain(prompts[0], max_new, lambda _: False)
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
            # Engine has no separate prefill timing. Instrument only the prefill
            # method (outside decode) below; preserve original decode loop.
            r = dict(outs=[out], t_decode=td, t_prefill=prefill_times[-1],
                     cycles=[[(0, 1, 0, 0.0)]] * (max_new - 1))
        else:
            r = eng.run_wave(prompts, mode, max_new, lambda _: False)
            torch.cuda.synchronize()
            wall = time.perf_counter() - start
        rows = [row for cycle in r['cycles'] for row in cycle]
        emitted = sum(row[1] for row in rows)
        verified = sum(row[2] for row in rows)
        ncycles = len(r['cycles'])
        assert all(len(o) == max_new for o in r['outs'])
        r.update(wall=wall, official_decode_tok_s=args.batch * (max_new - 1) / r['t_decode'],
                 fully_drained_e2e_tok_s=args.batch * max_new / wall,
                 ms_per_cycle=r['t_decode'] * 1000 / ncycles,
                 gamma_outer=(max_new - 1) / ncycles,
                 emit_per_row=emitted / len(rows), avg_k_b=verified / len(rows),
                 avg_verify_len=1 + verified / len(rows),
                 accepted_drafts=emitted - len(rows), verified_drafts=verified,
                 accept_rate=(emitted - len(rows)) / verified if verified else None)
        r.update(r.get('hybrid_metrics',{}))
        return r

    def one_cycle():
        if mode == 'cost':
            eng.run(('draft',args.batch)); eng.run(('pol',args.batch,'rag'))
            # Match run_wave's pinned asynchronous policy readback. A direct
            # GPU .item() here adds a different synchronization path to profiles.
            eng.hchoice.copy_(eng.choice, non_blocking=True); eng.evc.record()
            eng.evc.synchronize(); ci = int(eng.hchoice[0])
            key = ('ver',args.batch,eng.bucket_list(args.batch)[ci][0],'rag')
            eng.run(key)
            return key
        keys = eng.keys_for(args.batch,mode)
        for key in keys:eng.run(key)
        return keys[-1]

    prefill_times = []
    if single:
        original_prefill = eng.prefill
        def timed_prefill(prompt):
            torch.cuda.synchronize()
            st = time.perf_counter()
            y = original_prefill(prompt)
            torch.cuda.synchronize()
            prefill_times.append(time.perf_counter() - st)
            return y
        eng.prefill = timed_prefill
    meta['warmup'] = run(16)
    for repeat in range(args.repeats):
        r = run(128)
        meta['repeats'].append(r)
        meta['phase'] = f'repeat-{repeat + 1}'
        dump(args.output, meta)
        print(json.dumps(dict(method=args.method, B=args.batch, DET=args.det, repeat=repeat,
                              tok_s=r['official_decode_tok_s'], e2e=r['fully_drained_e2e_tok_s'])), flush=True)
    ref = meta['repeats'][0]['outs']
    meta['repeat_parity'] = all(r['outs'] == ref for r in meta['repeats'])
    if args.diagnostics:
        assert not single
        eng._max_new = 128
        ys = eng.prefill(prompts, list(range(args.batch))).tolist()
        outs = [[y] for y in ys]
        diagnostics = []
        for cycle in range(127):
            key = one_cycle()
            results = eng._wait(eng._readback(args.batch), args.batch)
            if hybrid:
                logits = eng.get_logits(key)
            elif mode=='cost':
                widths=torch.tensor([r[1+eng.k1]+1 for r in results],device=eng.dev)
                qs=widths.cumsum(0)-widths
                ix=(qs[:,None]+torch.arange(eng.k1,device=eng.dev)[None]).clamp_max(key[2]-1)
                logits=probes[key[2]][ix]
            else:
                logits = eng.probe_logits.view(args.batch, -1, model.c['vocab_size'])
            values, indices = logits.float().topk(8, dim=-1)
            values, indices = values.tolist(), indices.tolist()
            for b, row in enumerate(results):
                n = min(row[0], 128-len(outs[b]))
                for j in range(n):
                    diagnostics.append(dict(row=b, output_position=len(outs[b]),
                        token=row[1+j], cycle=cycle, top_ids=indices[b][j],
                        top_logits=values[b][j], margin=values[b][j][0]-values[b][j][1]))
                    outs[b].append(row[1+j])
            eng.act.copy_(torch.tensor([len(o)<128 for o in outs],device=eng.dev))
            if all(len(o)==128 for o in outs):
                break
        assert outs == ref, 'Non-pipelined diagnostic replay differs from timed output'
        meta['diagnostics'] = diagnostics
        meta['diagnostic_parity'] = True
    if args.cycle_trace and hybrid:
        assert not args.profile, 'Trace capture is diagnostic-only, never profile this graph'
        eng.trace_cycles=True
        eng.prefill(prompts,list(range(args.batch)))
        for key in eng.keys_for(args.batch,mode):
            del eng.graphs[key]
            eng.capture(key)
        eng.prefill(prompts,list(range(args.batch)))
        def readable(x):
            if isinstance(x,torch.Tensor):return x.tolist()
            if isinstance(x,dict):return {k:readable(v) for k,v in x.items()}
            if isinstance(x,list):return [readable(v) for v in x]
            return x
        trace=[]
        for cycle in range(10):
            key=one_cycle();torch.cuda.synchronize()
            N=args.batch*8 if key[0]=='hybrid' else key[2]
            trace.append(readable(eng.cycle_debug[N]))
        meta['first_10_cycles']=trace
    if args.profile:
        # Events outside torch.profiler distinguish policy/readback gaps from
        # CUDA graph tracing overhead. This diagnostic is outside timed runs;
        # event insertion itself adds a small amount of instrumentation work.
        eng.prefill(prompts, list(range(args.batch)))
        segments = []
        original_run = eng.run
        def event_run(key):
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record(); original_run(key); end.record()
            segments.append((key, start, end))
        eng.run = event_run
        try:
            for _ in range(3):
                one_cycle()
            torch.cuda.synchronize()
        finally:
            eng.run = original_run
        meta['unprofiled_graph_segments'] = [dict(key=list(key), ms=start.elapsed_time(end),
            gap_after_ms=end.elapsed_time(segments[i+1][1]) if i+1<len(segments) else None)
            for i,(key,start,end) in enumerate(segments)]
        meta['unprofiled_gap_scope'] = ('Three diagnostic cycles with CUDA Events, no torch.profiler; '
            'gaps include event insertion and pinned policy readback, not full run_wave host processing.')
        eng.prefill(prompts, list(range(args.batch)))
        keys = eng.keys_for(args.batch,mode)
        if mode=='cost':
            meta['graph_ms'] = None
        else:
            meta['graph_ms'] = sum(eng._time(key, reps=5) for key in keys)
        eng.prefill(prompts, list(range(args.batch)))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(3):
                one_cycle()
            torch.cuda.synchronize()
        trace = args.output.with_suffix('.trace.json')
        prof.export_chrome_trace(str(trace))
        meta['profile_trace'] = str(trace)
        meta['profile_events'] = [dict(name=e.key, count=e.count,
              self_device_us=getattr(e, 'self_device_time_total', 0), self_cpu_us=e.self_cpu_time_total)
              for e in prof.key_averages()]
    meta['phase'] = 'complete'
    dump(args.output, meta)
    assert meta['repeat_parity'], 'Within-cell repeated greedy output mismatch'


def summary(output, batches, repeats):
    cells = {}
    for path in output.glob('*.json'):
        d = json.loads(path.read_text())
        if d.get('phase') == 'complete' and len(d.get('repeats', [])) >= repeats:
            cells[d['method'], d['B'], d['DET']] = d
    results = []
    for B in batches:
        fg = cells.get(('fg-plain', B, 0))
        lc = cells.get(('lcs-plain', B, 0))
        if not fg or not lc:
            results.append(dict(B=B, status='NOT_RUN'))
            continue
        median = lambda d, field: statistics.median(r[field] for r in d['repeats'])
        fg_t, lc_t = [median(d, 'official_decode_tok_s') for d in (fg, lc)]
        diff = first_difference(lc['repeats'][0]['outs'], fg['repeats'][0]['outs'])
        delta = lc_t / fg_t - 1
        historical_delta = fg_t / HISTORICAL[B] - 1
        results.append(dict(B=B, status='PASS' if diff is None and abs(delta) <= .02 else 'FAIL',
                            parity=diff is None, first_difference=diff,
                            fg_plain_tok_s=fg_t, lcs_plain_tok_s=lc_t,
                            paired_deviation_pct=delta * 100,
                            historical_reference=HISTORICAL[B], fg_historical_deviation_pct=historical_delta * 100,
                            lcs_historical_deviation_pct=(lc_t / HISTORICAL[B] - 1) * 100,
                            lcs_fully_drained_e2e_tok_s=median(lc, 'fully_drained_e2e_tok_s')))
    single = cells.get(('fg-single-plain', 1, 0))
    batch = cells.get(('lcs-plain', 1, 0))
    single_result = dict(status='NOT_RUN')
    if single and batch:
        s = statistics.median(r['official_decode_tok_s'] for r in single['repeats'])
        b = statistics.median(r['official_decode_tok_s'] for r in batch['repeats'])
        single_result = dict(single_tok_s=s, batch_tok_s=b, speedup=b / s,
                             status='PASS' if b >= s else 'FAIL',
                             token_parity=single['repeats'][0]['outs'] == batch['repeats'][0]['outs'])
    result = dict(rows=results, b1_vs_legacy=single_result,
                  gate1_pass=all(r['status'] == 'PASS' for r in results) and single_result['status'] == 'PASS')
    dump(output / 'gate1-summary.json', result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def launch(args):
    assert args.repeats >= 2
    state = git_state(ROOT)
    assert state['branch'] == 'test' and not state['status'], state
    args.output.mkdir(parents=True, exist_ok=True)
    batches = [int(b) for b in args.batches.split(',')]
    order = [(B, m) for B in batches for m in ('fg-plain', 'lcs-plain')]
    if 1 in batches:
        order.append((1, 'fg-single-plain'))
    ledger = []
    for B, method in order:
        key = f'{method}-b{B}-det0'
        dest = args.output / (key + '.json')
        before = gpu_snapshot(args.gpu)
        assert idle_ok(before,args.idle_memory_mib), before
        cmd = [sys.executable, str(Path(__file__).resolve()), 'worker', '--method', method,
               '--batch', str(B), '--det', '0', '--gpu', str(args.gpu), '--model', args.model,
               '--fixture', args.fixture, '--fg-root', args.fg_root, '--tmax', str(args.tmax),
               '--repeats', str(args.repeats), '--output', str(dest)]
        entry = dict(key=key, command=cmd, before=before, returncode=None)
        ledger.append(entry)
        dump(args.output / 'launcher.json', dict(git=state, entries=ledger))
        print('START ' + key, flush=True)
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        with (args.output / (key + '.log')).open('w') as log:
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        entry['returncode'] = proc.returncode
        # CUDA process cleanup can be asynchronous with respect to exit.
        for _ in range(10):
            after = gpu_snapshot(args.gpu)
            if idle_ok(after,args.idle_memory_mib):
                break
            time.sleep(1)
        entry['after'] = after
        dump(args.output / 'launcher.json', dict(git=state, entries=ledger))
        print(f'END {key} rc={proc.returncode} GPU={after["memory_used_mib"]} MiB', flush=True)
        if proc.returncode or not idle_ok(after,args.idle_memory_mib):
            raise SystemExit(proc.returncode or 2)
    result = summary(args.output, batches, args.repeats)
    raise SystemExit(0 if result['gate1_pass'] else 3)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['gate1', 'worker', 'summarize'])
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--gpu', type=int, default=6)
    p.add_argument('--idle-memory-mib', type=int, default=0)
    p.add_argument('--batches', default='1,2,4,8,16')
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--det', type=int, choices=[0, 1], default=0)
    p.add_argument('--method', choices=['fg-plain','fg-fixed','fg-cost','lcs-plain','fg-single-plain','lcs',
        'lcsh-dflash-fixed','lcsh-dflash-cost','lcsh-dspark-fixed','lcsh-dspark-cost',
        'lcsh-dflash2-fixed','lcsh-dflash2-cost'], default='lcs-plain')
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--profile', action='store_true')
    p.add_argument('--diagnostics', action='store_true')
    p.add_argument('--cycle-trace', action='store_true')
    p.add_argument('--tmax', type=int, default=2304)
    p.add_argument('--fg-root', default='/homes/ruoxi07/repo/floodgates-official')
    p.add_argument('--model', default='/homes/ruoxi07/models/Ouro-2.6B-Thinking')
    p.add_argument('--dflash-base', default='/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash')
    p.add_argument('--dflash2-base', default='/homes/ruoxi07/models/Ouro-2.6B-Thinking-DFlash2')
    p.add_argument('--dspark-checkpoint', default='/homes/ruoxi07/experiments/ouro-hybrid-dflash-20261202/checkpoints/B3b_DSparkMarkov/checkpoint.pt')
    p.add_argument('--fixture', default='/homes/ruoxi07/lcs-lcsh-20261202/e38/ouro-reference-fixture.json')
    args = p.parse_args()
    if args.action == 'worker':
        worker(args)
    elif args.action == 'gate1':
        launch(args)
    else:
        summary(args.output, [int(b) for b in args.batches.split(',')], args.repeats)


if __name__ == '__main__':
    main()
