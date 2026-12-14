"""Run registered D1 sequentially with project-specific cutoff cancellation.

No screen capture or progress polling. Cancellation starts 30 seconds before
the user's 17:55 IST deadline, allowing native process cleanup.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import subprocess
import sys
import threading
import psutil
from ras_commander import init_ras_project, RasCmdr

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'digital_twin/sivasagar/results/raw_imerg_d1'
PROJECT = ROOT/'digital_twin/sivasagar/hecras_c600_d4_grid_rawimergd1'
STOP_AT = datetime.fromisoformat('2026-11-17T17:54:30+05:30')
HARD_CUTOFF = '2026-11-17T17:55:00+05:30'
OUT.mkdir(exist_ok=True)
assert datetime.now(timezone.utc) < STOP_AT, 'Deadline already reached; not starting'
if '--resume-built' in sys.argv:
    build = json.loads((OUT/'build.json').read_text())
    assert build['build_pass'] and build['compiled_raw_terrain_tables_verified']
else:
    with (OUT/'build.log').open('w', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-u', str(HERE/'75_build_raw_imerg_d1.py')], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
ras = init_ras_project(str(PROJECT), '7.0.1')
stopped = threading.Event()
active_process = None

def cutoff():
    stopped.set()
    record = dict(status='stopped_incomplete_at_deadline', requested_cutoff=HARD_CUTOFF,
                  cancellation_started_utc=datetime.now(timezone.utc).isoformat())
    try:
        record['native_tree_stopped'] = RasCmdr.cancel_plan('01', ras_object=ras, timeout_seconds=3)
    except Exception as error:
        record['native_cancel_error'] = repr(error)
    child = active_process
    if child is not None and child.poll() is None:
        try:
            parent = psutil.Process(child.pid)
            processes = parent.children(recursive=True) + [parent]
            for process in reversed(processes):
                try:
                    process.terminate()
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(processes, timeout=3)
            for process in alive:
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    pass
            psutil.wait_procs(alive, timeout=3)
        except psutil.NoSuchProcess:
            pass
    record['cancellation_finished_utc'] = datetime.now(timezone.utc).isoformat()
    record['note'] = 'No incomplete output is an accuracy verdict. Scoring stopped with computation if cutoff reached.'
    (OUT/'cutoff_status.json').write_text(json.dumps(record, indent=2))
    print('Deadline cancellation complete', flush=True)

timer = threading.Timer(max(0, (STOP_AT-datetime.now(timezone.utc)).total_seconds()), cutoff)
timer.daemon = True
timer.start()
(OUT/'run_status.json').write_text(json.dumps(dict(status='running', started_utc=datetime.now(timezone.utc).isoformat(),
    requested_cutoff=HARD_CUTOFF, cancellation_scheduled=str(STOP_AT), runner_pid=__import__('os').getpid()), indent=2))
try:
    for stage, command in [
        ('compute', [sys.executable, '-u', str(HERE/'34_run_grid_project.py'), 'rawimergd1', '432']),
        ('score', [sys.executable, '-u', str(HERE/'69_score_channel_c3.py'), 'rawimergd1']),
    ]:
        if stopped.is_set() or datetime.now(timezone.utc) >= STOP_AT:
            raise RuntimeError('Deadline reached; no further stages')
        print('Starting '+stage, flush=True)
        with (OUT/(stage+'.log')).open('w', encoding='utf-8') as log:
            active_process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            code = active_process.wait()
        if stopped.is_set():
            raise RuntimeError('Interrupted at cutoff; not a completed test')
        if code:
            raise RuntimeError(stage+' failed; inspect log')
        print('Completed '+stage, flush=True)
    (OUT/'pipeline_complete.json').write_text(json.dumps(dict(completed_utc=datetime.now(timezone.utc).isoformat(),
        verdict=json.loads((OUT/'hydraulic_verdict.json').read_text())), indent=2))
finally:
    timer.cancel()
    if stopped.is_set():
        timer.join(timeout=20)
    elif active_process is not None and active_process.poll() is None:
        cutoff()
