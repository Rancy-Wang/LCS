"""Real owned subprocesses with simulated NVML; requires no GPU or model."""
import subprocess
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'benchmarks'))
from gpu_guard import run_monitored


def test_normal_completion(tmp_path):
    path=tmp_path/'normal.log'
    with path.open('w') as log:
        result=run_monitored([sys.executable,'-c','print("complete")'],log,0,
                             poll_seconds=.01,query=lambda gpu:[])
    assert result['returncode']==0 and not result['external'] and result['monitor_error'] is None
    assert path.read_text().strip()=='complete'


def test_foreign_process_survives(tmp_path):
    sleeper=[sys.executable,'-c','import time; time.sleep(20)']
    foreign=subprocess.Popen(sleeper)
    owned=[]
    try:
        with (tmp_path/'foreign.log').open('w') as log:
            result=run_monitored(sleeper,log,0,poll_seconds=.01,
                on_start=owned.append,query=lambda gpu:[owned[0],foreign.pid])
        assert result['pid']==owned[0] and result['returncode']<0
        assert result['external'][0]['pids']==[foreign.pid]
        assert foreign.poll() is None
    finally:
        foreign.terminate();foreign.wait(timeout=5)


def test_monitor_failure_stops_owned_worker(tmp_path):
    def broken_query(gpu):raise RuntimeError('simulated NVML failure')
    with (tmp_path/'failure.log').open('w') as log:
        result=run_monitored([sys.executable,'-c','import time; time.sleep(20)'],log,0,
                             poll_seconds=.01,query=broken_query)
    assert result['returncode']<0 and not result['external']
    assert 'simulated NVML failure' in result['monitor_error']
