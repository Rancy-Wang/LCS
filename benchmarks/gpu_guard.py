"""Monitor one owned benchmark child; never signal a process discovered by NVML."""
import subprocess
import time


def compute_pids(gpu):
    output=subprocess.check_output(['nvidia-smi','-i',str(gpu),
        '--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True)
    return [int(s) for s in output.split()]


def stop_owned(child):
    if child.poll() is not None:return
    child.terminate()
    try:child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        child.kill();child.wait(timeout=15)


def run_monitored(command,stdout,gpu,poll_seconds=2,query=compute_pids,on_start=None):
    child=subprocess.Popen(command,stdout=stdout,stderr=subprocess.STDOUT)
    result=dict(pid=child.pid,external=[],monitor_error=None)
    try:
        if on_start:on_start(child.pid)
        while child.poll() is None:
            try:
                foreign=[pid for pid in query(gpu) if pid!=child.pid]
            except Exception as exc:
                result['monitor_error']=repr(exc);stop_owned(child);break
            if foreign:
                result['external'].append(dict(time=time.time(),pids=foreign))
                stop_owned(child);break
            time.sleep(poll_seconds)
        result['returncode']=child.wait()
    except BaseException:
        stop_owned(child)
        raise
    return result
