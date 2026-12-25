"""Shared admission, source attestation and non-evaluation fixtures."""

import argparse
import gc
import hashlib
import os
import sys
import time
from pathlib import Path

from bench_ouro_2k import ROOT, dump, git_state, gpu_snapshot, idle_ok
from gpu_guard import run_monitored

sys.path.insert(0, str(ROOT))
H = Path("/homes/ruoxi07")
MINI = H / "models/Inkling-2-Mini"
VAR = H / "models/TML-d24-varloop-research"
LEGACY = H / "experiments/inkling2-lcs-20261203/scripts/inkling2_standalone_engine.py"
CASES = {"mini3": (MINI, 3), "var3": (VAR, 3), "var4": (VAR, 4), "var5": (VAR, 5)}
LENGTHS = (0, 128, 1023, 1024, 1025, 1200, 2048)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def template(tok, text, effort=0.2):
    return tok.apply_chat_template(
        [dict(role="user", content=text)],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        reasoning_effort=effort,
    )


def probe(tok, L):
    if L == 0:
        return template(tok, "What is 7 plus 8?")
    # Fixed-length continuation probes. No corpus, external answers or generated IDs.
    seq = tok.encode(
        "Monday Tuesday Wednesday Thursday Friday Saturday Sunday\n"
        "January February March April May June July August September October November December\n",
        add_special_tokens=False,
    )
    return (seq * (L // len(seq) + 1))[:L]


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("stage")
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--uuid", required=True)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--cases", default=",".join(CASES))
    p.add_argument("--worker", action="store_true")
    p.add_argument("--reuse", type=Path)
    p.add_argument("--diagnostic", action="store_true")
    p.add_argument("--native", action="store_true")
    return p


def run(a, work):
    root = a.output.resolve()
    assert not root.is_relative_to(ROOT)
    assert a.gpu >= 0
    state = git_state(ROOT)
    assert state["branch"] == "test" and not state["status"], state
    if not a.worker:
        root.mkdir(parents=True, exist_ok=False)
        before = gpu_snapshot(a.gpu)
        dump(root / "before.json", before)
        assert (
            before["host"].split(".")[0] in ("a10", "a11", "a12", "a13")
            and a.uuid in before["gpu"]
            and idle_ok(before, 4)
        ), before
        os.environ.update(
            CUDA_VISIBLE_DEVICES=a.uuid,
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            PYTHONDONTWRITEBYTECODE="1",
            LCS_EXPECT_HEAD=state["head"],
        )
        with (root / "worker.log").open("w") as log:
            result = run_monitored(
                [sys.executable, "-Bu", *sys.argv, "--worker"],
                log,
                a.gpu,
                on_start=lambda pid: dump(
                    root / "pid.json", dict(pid=pid, git=state, argv=sys.argv)
                ),
            )
        dump(root / "exit.json", result)
        after = gpu_snapshot(a.gpu)
        dump(root / "after.json", after)
        print(result)
        assert (
            result["returncode"] == 0
            and not result["external"]
            and not result["monitor_error"]
        )
        assert not after["selected_compute_apps"] and after["memory_used_mib"] <= 4
        return
    assert (
        os.environ["LCS_EXPECT_HEAD"] == state["head"]
        and os.environ["CUDA_VISIBLE_DEVICES"] == a.uuid
    )
    import torch
    import transformers
    import triton

    import lcs
    from lcs.models.inkling2_weights import extract, load_hf

    assert Path(lcs.__file__).resolve().is_relative_to(ROOT)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        8,
        0,
    )
    torch.cuda.set_per_process_memory_fraction(0.85)
    torch.set_num_threads(12)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(12)
    meta = dict(
        git=state,
        argv=sys.argv,
        uuid=a.uuid,
        python=sys.executable,
        paths={v.__name__: v.__file__ for v in [lcs, torch, triton, transformers]},
        versions={v.__name__: v.__version__ for v in [torch, triton, transformers]},
    )
    dump(root / "worker.json", meta)
    with torch.inference_mode():
        if a.stage == "micro":
            work(a, None, None, root)
            return
        if a.stage == "indexed":
            from inkling2_gemv import gemv_test, shape_test

            gemv_test(root)
            shape_test(root)
            return
        if a.stage == "gemv":
            from inkling2_gemv import inspect_gemv

            inspect_gemv(root)
            return
        from lcs.models.inkling2 import Layout
        from lcs.models.inkling2_weights import pack_experts

        checking = a.stage == "ar" and Path(sys.argv[0]).name == "check_inkling2.py"
        if not a.native:
            from lcs.engines.inkling2_fused import fusion

            ops = fusion()
            dump(
                root / "fusion.json",
                dict(
                    rms=ops.rules,
                    proj=ops.projs,
                    gate=ops.gate_ok,
                    route=ops.route_ok,
                    output=ops.combine_ok,
                ),
            )
            torch.cuda.empty_cache()
        last = None
        checks_report = None
        w = None
        for case in a.cases.split(","):
            path, r = CASES[case]
            print("START", case, time.ctime(), flush=True)
            dest = root / case
            dest.mkdir()
            tok = transformers.AutoTokenizer.from_pretrained(
                path, local_files_only=True
            )
            assert template(tok, "What is 7 plus 8?") == template(
                tok, "What is 7 plus 8?", "low"
            )
            assert (tok.eos_token_id, tok.pad_token_id) == (200006, 199999)
            torch.cuda.reset_peak_memory_stats()
            layout = Layout.read(path, r)
            fresh = (
                last != path
                or a.diagnostic
                or (
                    checking
                    and (
                        not a.reuse
                        or not all(
                            (a.reuse / case / f"hf-{length}.pt").is_file()
                            for length in LENGTHS
                        )
                    )
                )
            )
            if fresh:
                w = None
                gc.collect()
                torch.cuda.empty_cache()
                hf, layout = load_hf(path, r)
                print("CPU converted", time.ctime())
                if a.stage == "ar" and Path(sys.argv[0]).name == "check_inkling2.py":
                    from lcs.models.inkling2_weights import audit

                    checks = audit(path, hf)
                    counters = {
                        k: sum(row[k] for row in checks)
                        for k in ["n", "bad", "raw_fp32_bad"]
                    }
                    print("Quantization audit", counters)
                    checks_report = dict(**counters, rows=checks)
                    dump(dest / "dequant.json", checks_report)
                hf.to("cuda:0")
                assert hf.config.loop_num_passes == r
            else:
                print("Reusing identical checkpoint tensors for depth", r)
                w.layout = layout
                hf = None
                if checking:
                    dump(dest / "dequant.json", checks_report)
            info = dict(
                case=case,
                model=str(path),
                R=r,
                layout=list(layout.physical),
                template=sha(path / "chat_template.jinja"),
                cfg=sha(path / "config.json"),
                git=state["head"],
                gpu=a.uuid,
            )
            dump(dest / "model.json", info)
            if a.stage == "ar" and Path(sys.argv[0]).name == "check_inkling2.py":
                from check_inkling2 import reference

                reference(hf, layout, tok, dest, a)
                if a.diagnostic:
                    from inkling2_diagnostic import collect

                    collect(hf, layout, tok, dest)
            if fresh:
                w = extract(hf, layout)
                del hf
                gc.collect()
                torch.cuda.empty_cache()
                opt = Path(sys.argv[0]).name == "bench_inkling2_opt.py"
                if not a.native and (opt or checking or a.stage not in ("ar", "tune")):
                    pack_experts(w)
                last = path
            print("Model ready", time.ctime(), torch.cuda.memory_allocated() / 2**30)
            work(a, w, tok, dest)
            gc.collect()
            torch.cuda.empty_cache()
            p = dict(
                allocated=torch.cuda.max_memory_allocated() / 2**30,
                reserved=torch.cuda.max_memory_reserved() / 2**30,
            )
            dump(dest / "peak.json", p)
            assert p["reserved"] <= 70, p
            print("PASS", case, p, time.ctime())
