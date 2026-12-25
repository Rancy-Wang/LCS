"""Run the unmodified upstream package in its own interpreter on one admitted GPU."""

import argparse
import os
import sys
import time
from pathlib import Path

from bench_inkling2_math500 import BUDGET, FIVE, samples
from gpu_guard import compute_pids, run_monitored
from inkling2_run import (
    MINI,
    ROOT,
    dump,
    git_state,
    gpu_snapshot,
    idle_ok,
    probe,
    template,
)


def launch(a):
    import psutil

    out = a.output
    state = git_state(ROOT)
    assert (
        state["branch"] == "test"
        and not state["status"]
        and not out.is_relative_to(ROOT)
    )
    out.mkdir(parents=True, exist_ok=False)
    before = gpu_snapshot(a.gpu)
    dump(out / "before.json", before)
    assert idle_ok(before, 4) and a.uuid in before["gpu"]
    os.environ.update(
        CUDA_VISIBLE_DEVICES=a.uuid,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    owned = set()

    def start(pid):
        owned.add(pid)
        dump(out / "pid.json", dict(pid=pid, git=state, argv=sys.argv))

    def query(gpu):
        # SGLang schedules on a child of Engine. Only known descendants
        # of this worker are covered by the same reservation.
        pids = compute_pids(gpu)
        for pid in list(owned):
            try:
                owned.update(
                    p.pid for p in psutil.Process(pid).children(recursive=True)
                )
            except psutil.NoSuchProcess:
                pass
        return [pid for pid in pids if pid not in owned]

    with (out / "worker.log").open("w") as log:
        result = run_monitored(
            [sys.executable, "-Bu", *sys.argv, "--worker"],
            log,
            a.gpu,
            query=query,
            on_start=start,
        )
    result["owned"] = sorted(owned)
    dump(out / "exit.json", result)
    for _ in range(30):
        if not compute_pids(a.gpu):
            break
        time.sleep(1)
    after = gpu_snapshot(a.gpu)
    dump(out / "after.json", after)
    print(result)
    assert (
        not result["external"]
        and not result["monitor_error"]
        and after["memory_used_mib"] <= 4
        and not after["selected_compute_apps"]
    )
    sys.exit(result["returncode"])


def measure(e, ids, budget, force=False):
    e.flush_cache()
    tic = time.perf_counter()
    first = None
    for chunk in e.generate(
        input_ids=ids,
        sampling_params=dict(
            temperature=0,
            max_new_tokens=budget,
            ignore_eos=force,
            stop_token_ids=[] if force else [200006],
        ),
        stream=True,
    ):
        if first is None:
            first = time.perf_counter()
    end = time.perf_counter()
    assert first and chunk["meta_info"]["completion_tokens"] == len(chunk["output_ids"])
    return dict(
        ids=ids,
        tokens=chunk["output_ids"],
        meta=chunk["meta_info"],
        prefill=first - tic,
        decode=end - first,
        e2e=end - tic,
    )


def worker(a):
    import importlib.metadata

    import sglang
    import torch
    import transformers

    print("upstream", sys.executable, sglang.__file__, flush=True)
    assert Path(sglang.__file__).resolve().is_relative_to(a.upstream)
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        8,
        0,
    )
    kwargs = dict(
        model_path=str(MINI),
        dtype="bfloat16",
        tp_size=1,
        context_length=4096,
        max_running_requests=1,
        mem_fraction_static=0.82,
    )
    if a.backend != "auto":
        kwargs["attention_backend"] = a.backend
    if a.eager:
        kwargs["disable_cuda_graph"] = True
    meta = dict(
        version=importlib.metadata.version("sglang"),
        cuda=torch.version.cuda,
        torch=torch.__version__,
        transformers=transformers.__version__,
        gpu=torch.cuda.get_device_name(),
        source=git_state(a.upstream),
        options=kwargs,
    )
    print(meta, flush=True)
    dump(a.output / "meta.json", meta)
    e = sglang.Engine(**kwargs)
    try:
        tok = transformers.AutoTokenizer.from_pretrained(MINI, local_files_only=True)
        assert tok.eos_token_id == 200006
        ids = probe(tok, 2048)
        measure(e, ids, 9, True)
        for i in range(3):
            row = measure(e, ids, 129, True)
            print("2K", i, 1000 * row["decode"] / 128)
            dump(a.output / f"steady-{i}.json", row)
        data = samples()
        for i in FIVE:
            for j in range(2):
                tic = time.perf_counter()
                ids = template(tok, data[i]["problem"])
                prep = time.perf_counter() - tic
                row = measure(e, ids, BUDGET)
                row["e2e"] += prep
                print(i, j, len(row["tokens"]), row["decode"], row["e2e"])
                dump(a.output / f"math-{i}-{j}.json", row)
    finally:
        e.shutdown()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, required=True)
    p.add_argument("--uuid", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--upstream", type=Path, required=True)
    p.add_argument("--backend", default="auto")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--worker", action="store_true")
    a = p.parse_args()
    if a.worker:
        worker(a)
    else:
        launch(a)
