"""Fixed development workload and Windows memory sampling; no application changes."""
import argparse
import ctypes as C
from ctypes import wintypes as W
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
from statistics import median
import threading
from time import perf_counter, sleep

from scripts.evaluate_final import check_checkpoint, load_records, distribution, CHECKPOINT

MiB = 1024**2
DWORD = C.c_uint32
SIZE_T = C.c_size_t
U64 = C.c_uint64

# Mirror Windows native structures with explicit field widths/alignment.
# WorkingSetSize measures resident pages; PrivateUsage measures private commit.
# These overlap conceptually and must not be added as separate RAM allocations.
class MemoryCounters(C.Structure):
    _fields_ = [('cb', DWORD), ('PageFaultCount', DWORD)] + [(k, SIZE_T) for k in
        ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
         'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage','PrivateUsage')]

class MemoryStatus(C.Structure):
    _fields_ = [('dwLength', DWORD), ('dwMemoryLoad', DWORD)] + [(k,U64) for k in
        ('ullTotalPhys','ullAvailPhys','ullTotalPageFile','ullAvailPageFile','ullTotalVirtual','ullAvailVirtual','ullAvailExtendedVirtual')]

class PowerStatus(C.Structure):
    _fields_ = [('ACLineStatus',C.c_ubyte),('BatteryFlag',C.c_ubyte),('BatteryLifePercent',C.c_ubyte),
                ('SystemStatusFlag',C.c_ubyte),('BatteryLifeTime',DWORD),('BatteryFullLifeTime',DWORD)]

# Measure Python and llama.cpp separately using Windows process/system APIs.
# Runtime already loaded at baseline; GPU allocations are not measured.
class WindowsSampler:
    def __init__(self,pid):
        if os.name != 'nt': raise RuntimeError('Windows required for this measurement')
        self.kernel = C.WinDLL('kernel32', use_last_error=True)
        self.psapi = C.WinDLL('psapi', use_last_error=True)
        k,p = self.kernel,self.psapi
        k.OpenProcess.argtypes=[DWORD,W.BOOL,DWORD]; k.OpenProcess.restype=W.HANDLE
        k.CloseHandle.argtypes=[W.HANDLE]; k.CloseHandle.restype=W.BOOL
        k.GlobalMemoryStatusEx.argtypes=[C.POINTER(MemoryStatus)]; k.GlobalMemoryStatusEx.restype=W.BOOL
        k.GetSystemPowerStatus.argtypes=[C.POINTER(PowerStatus)]; k.GetSystemPowerStatus.restype=W.BOOL
        k.GetExitCodeProcess.argtypes=[W.HANDLE,C.POINTER(DWORD)]; k.GetExitCodeProcess.restype=W.BOOL
        p.GetProcessMemoryInfo.argtypes=[W.HANDLE,C.POINTER(MemoryCounters),DWORD]; p.GetProcessMemoryInfo.restype=W.BOOL
        # Open read/query handles for the current Python process and supplied llama PID.
        # Close any handles already opened if initialization fails.
        self.handles={}
        try:
            for name, number in [('python',os.getpid()),('llama',pid)]:
                h=k.OpenProcess(0x1000|0x10,False,number)
                if not h: raise C.WinError(C.get_last_error())
                self.handles[name]=h
        except BaseException:
            self.close(); raise
    def close(self):
        for h in self.handles.values(): self.kernel.CloseHandle(h)
        self.handles.clear()
    # Check both processes are alive; sample working set and private commit in MiB.
    # GetExitCodeProcess uses STILL_ACTIVE=259; propagate memory API errors.
    def sample(self):
        row={}
        for name,h in self.handles.items():
            code=DWORD()
            if not self.kernel.GetExitCodeProcess(h,C.byref(code)):
                raise C.WinError(C.get_last_error())
            if code.value != 259: raise RuntimeError(f'{name} process exited')
            m=MemoryCounters(); m.cb=C.sizeof(m)
            if not self.psapi.GetProcessMemoryInfo(h,C.byref(m),m.cb): raise C.WinError(C.get_last_error())
            row[name+'_working_set_mib']=m.WorkingSetSize/MiB
            row[name+'_private_mib']=m.PrivateUsage/MiB
        # Available physical memory is a system-level counter, not app-specific usage.
        # AC status is reported by Windows; unknown or failed power reads become None.
        # Reported transitions alone do not establish physical power-source changes.
        s=MemoryStatus(); s.dwLength=C.sizeof(s)
        if not self.kernel.GlobalMemoryStatusEx(C.byref(s)): raise C.WinError(C.get_last_error())
        row.update(available_ram_mib=s.ullAvailPhys/MiB,total_ram_mib=s.ullTotalPhys/MiB)
        p=PowerStatus()
        if self.kernel.GetSystemPowerStatus(C.byref(p)):
            row['ac_online']={0:False,1:True}.get(p.ACLineStatus)
            row['battery_percent']=p.BatteryLifePercent if p.BatteryLifePercent<=100 else None
        else: row.update(ac_online=None,battery_percent=None)
        return row

# Background sampling thread labels samples by application stage, using a lock
# for stage changes and sample collection and an event for cooperative shutdown.
# Default 250 ms spacing is approximate and sampler overhead is included.
class Recorder:
    def __init__(self,sampler,interval=.25):
        self.sampler=sampler; self.interval=interval; self.rows=[]; self.error=None
        self.start=perf_counter(); self.stage='runtime_idle'; self.lock=threading.Lock(); self.stop=threading.Event()
        self.thread=threading.Thread(target=self._run,daemon=True)
    def mark(self,stage):
        with self.lock: self.stage=stage
    # Use a common monotonic time origin for correlating samples and requests.
    def take(self):
        with self.lock:
            row=self.sampler.sample(); row.update(elapsed_s=perf_counter()-self.start,stage=self.stage)
            self.rows.append(row)
    def _run(self):
        try:
            while not self.stop.is_set():
                self.take(); self.stop.wait(self.interval)
        except Exception as exc: self.error=repr(exc)
    def __enter__(self):
        self.take(); self.thread.start(); return self
    # Stop and join the sampling thread before closing native process handles.
    def __exit__(self,*args):
        self.stop.set(); self.thread.join(); self.sampler.close()
    def check(self):
        if self.error: raise RuntimeError('Memory sampler failed: '+self.error)

FIELDS=('python_working_set_mib','python_private_mib','llama_working_set_mib','llama_private_mib','available_ram_mib')

# Group individual run/warmup labels into aggregate stages; report sample
# counts, medians and observed extrema. Sampled maxima may miss true peaks.
def memory_summary(samples):
    stages={}
    for row in samples:
        label='measured_inference' if row['stage'].startswith('run_') else ('warmup' if row['stage'].startswith('warmup_') else row['stage'])
        stages.setdefault(label,[]).append(row)
    return {label:{'samples':len(rows),**{key:{'median':median(r[key] for r in rows),'min':min(r[key] for r in rows),'max':max(r[key] for r in rows)} for key in FIELDS}} for label,rows in stages.items()}

# Same dev D001 question and empty history every time; two warmups by default.
# Use the frozen application; reject unexpected no-generation/gate/truncation
# outcomes instead of treating them as successful timing measurements.
def run_fixed(app,question,rec,repeat,warmups):
    rows=[]
    for i in range(warmups+repeat):
        rec.check(); warm=i<warmups; label=f'warmup_{i+1}' if warm else f'run_{i-warmups+1:02d}'
        rec.mark(label); rec.take(); start=perf_counter()-rec.start
        report=app.ask(question,[])
        end=perf_counter()-rec.start; rec.take(); rec.check()
        rec.mark('between_requests')
        t=report['telemetry']; g=report['generation']
        if not t['generation_attempted'] or not report['relevance_gate']['accepted'] or g.get('truncated'):
            raise RuntimeError(f'Unexpected fixed-workload result: {label}')
        # Capture app wall time, native prefill/decode rates, output and source IDs.
        # Compare answers and rankings to check logical workload consistency.
        row={'id':label,'warmup':warm,'start_s':start,'end_s':end,'telemetry':t,
             'runtime_timings':g['runtime_timings'],'answer':g['answer'],'stop_type':g['stop_type'],
             'source_ids':[s['chunk_id'] for s in report['sources']]}
        rows.append(row)
        print(f"{label}: {t['total_ms']/1000:.2f}s | prefill {t['prefill_tokens_per_second']:.2f} t/s | decode {t['decode_tokens_per_second']:.2f} t/s | tokens {t['prompt_tokens']}/{t['generated_tokens']}",flush=True)
    return rows

# Exclude warmups from latency statistics but retain warmup memory samples.
# Saved 12 measured requests: identical outputs/rankings, 787 input/35 output,
# median 7.117 s, P95/max 9.142 s; inference ~96.64% of mean latency.
# Separate held-out latency median 6.075 s, P95 80.319 s: extreme spikes were
# not reproduced by this fixed workload. Do not infer hardware-level causality.
def summarize(rows,samples):
    measured=[r for r in rows if not r['warmup']]
    metrics={key:distribution([r['telemetry'][key] for r in measured]) for key in
        ('total_ms','retrieval_ms','context_preparation_ms','inference_ms','prompt_tokens','generated_tokens','prefill_tokens_per_second','decode_tokens_per_second')}
    return {'measured_requests':len(measured),'metrics':metrics,'unique_answers':len({r['answer'] for r in measured}),
            'unique_source_rankings':len({tuple(r['source_ids']) for r in measured}),
            'memory_by_stage_mib':memory_summary(samples),
            'ac_status_observed':sorted({str(r['ac_online']) for r in samples})}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--llama-pid',type=int,required=True)
    p.add_argument('--backend-label',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--repeat',type=int,default=12)
    p.add_argument('--warmups',type=int,default=2)
    args=p.parse_args()
    if args.llama_pid<=0 or args.llama_pid==os.getpid() or not 1<=args.repeat<=50 or not 0<=args.warmups<=5: p.error('Invalid PID or repeat count')
    if args.output.exists(): p.error('Output already exists')
    check_checkpoint(); records,expected=load_records('dev')
    question=next(r['question'] for r in records if r['id']=='D001')
    # Verify the provided PID actually owns the configured loopback listener (via Windows PowerShell).
    import subprocess
    # Confirm provided PID uniquely owns the loopback inference server listener.
    # Do not silently sample a different llama.cpp instance.
    owner=subprocess.check_output(['powershell.exe','-NoProfile','-Command',"(Get-NetTCPConnection -State Listen -LocalAddress 127.0.0.1 -LocalPort 8080).OwningProcess | Sort-Object -Unique"],text=True).strip().splitlines()
    if owner != [str(args.llama_pid)]: raise RuntimeError('PID does not uniquely own 127.0.0.1:8080')
    with Recorder(WindowsSampler(args.llama_pid)) as rec:
        sleep(2); rec.check(); rec.mark('initializing')
        from src.application import LocalRAGApplication
        app=LocalRAGApplication()
        actual={'data/atlas_kb/'+d.source_path:d.content_hash for d in app.engine.documents}
        if actual!=expected or len(app.engine.chunks)!=117: raise RuntimeError('Frozen corpus mismatch')
        runtime=app.engine.client.verify_server()
        # Measure actual array nbytes: 117 x 384 float32 = 179,712 bytes (175.5 KiB).
        # This is only the dense matrix, not all Python/encoder/index memory.
        matrix=app.engine.dense.matrix
        index={'shape':list(matrix.shape),'dtype':str(matrix.dtype),'nbytes':int(matrix.nbytes)}
        rec.mark('engine_idle'); sleep(2); rec.check()
        rows=run_fixed(app,question,rec,args.repeat,args.warmups)
        rec.mark('post_inference_idle'); sleep(2); rec.check()
    rec.check()
    # Saved measured-inference medians: Python working set ~254 MiB, private
    # ~813 MiB; llama.cpp private commit ~2.19 GiB. Minimum available RAM ~271 MiB.
    # Low available RAM and reported AC changes are possible confounders, not proof
    # of paging, throttling or the cause of held-out spikes. No GPU/OS counters
    # for those causes were collected. Short run is not a memory-leak test.
    summary=summarize(rows,rec.rows)
    report={'application_commit':CHECKPOINT,'timestamp_utc':datetime.now(timezone.utc).isoformat(),
            'runner_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'platform':platform.platform(),
            'runtime':runtime,'backend_label_operator_supplied':args.backend_label,'llama_pid':args.llama_pid,'python_pid':os.getpid(),
            'question_id':'D001','question':question,'warmups':args.warmups,'repeat':args.repeat,'startup_ms':app.engine.startup_ms,
            'dense_matrix':index,'sample_interval_s':rec.interval,'summary':summary,'requests':rows,'memory_samples':rec.rows,
            'limitations':'Fixed dev workload, not heldout. Sampled maxima are lower bounds on true peaks. Runtime already loaded at baseline. Python baseline includes measurement imports. Process working sets overlap; private bytes are commit, not RAM. GPU allocations, clocks, temperatures and utilization are not measured. App latency excludes browser transport and is measured with sampler active. Backend label is operator supplied.'}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as f: json.dump(report,f,indent=2,allow_nan=False); f.write('\n')
    print(json.dumps({'dense_matrix':index,'summary':summary},indent=2),flush=True)
    print('Saved:',args.output)

if __name__=='__main__': main()
