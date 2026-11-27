"""Bounded, self-owned process cancellation probes. Standard library except optional Qt."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid

TTL = 8.0
SCRIPT = Path(__file__).resolve()
METHODS = ['group_kill_once', 'legacy_repeat_kill', 'term_then_kill',
           'direct_known_pids', 'cooperative_stop', 'thread_group_kill_once']

def write_json(path, value):
    path.write_text(json.dumps(value, indent=2)+'\n', encoding='utf8')

def identity(token):
    return dict(token=token, pid=os.getpid(), ppid=os.getppid(),
                pgid=os.getpgrp() if os.name=='posix' else None,
                sid=os.getsid(0) if os.name=='posix' else None,
                uid=os.getuid() if os.name=='posix' else None)

def fixture(role, folder, token):
    """Only this script creates these tiny fixtures. No model or application imports."""
    deadline=time.monotonic()+TTL
    if os.name=='posix':
        # Independent hard bound, including a stalled fixture loop. Applies only
        # inside this newly launched fixture, never to the user/application.
        signal.signal(signal.SIGALRM,signal.SIG_DFL)
        signal.alarm(int(TTL)+2)
    child=None
    if role=='root':
        child=subprocess.Popen([sys.executable,'-I','-B',str(SCRIPT),'--_fixture','leaf',
                                '--output',str(folder),'--_token',token],
                               stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    info=identity(token);info['deadline_monotonic']=deadline
    write_json(folder/(role+'_ready.json'),info)
    try:
        while time.monotonic()<deadline and not (folder/'STOP').exists():
            (folder/(role+'_heartbeat')).write_text(str(time.monotonic()))
            time.sleep(.04)
    finally:
        write_json(folder/(role+'_exiting.json'),identity(token))
        if child is not None:
            # Keep the child's PID unreaped until normal fixture shutdown. This
            # pins the identity for the controlled direct-child signal case.
            (folder/'STOP').touch()
            try:child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                child.kill();child.wait(timeout=2)
    return 0

def read_ready(folder, role, token, timeout=3):
    deadline=time.monotonic()+timeout;path=folder/(role+'_ready.json')
    while time.monotonic()<deadline:
        try:
            value=json.loads(path.read_text())
            if value['token']!=token:raise RuntimeError('Fixture ownership token mismatch')
            return value
        except (FileNotFoundError,json.JSONDecodeError):time.sleep(.02)
    raise TimeoutError(role+' fixture did not become ready')

def process_state(pid, group):
    """Read only one known PID. ps avoids sending a probe signal to other jobs."""
    try:
        result=subprocess.run(['ps','-p',str(pid),'-o','pid=,ppid=,pgid=,stat='],
                              capture_output=True,text=True,timeout=1)
        text=result.stdout.strip()
        if result.returncode==1 and not text:return dict(state='absent')
        if result.returncode!=0:return dict(state='unknown',detail=result.stderr.strip())
        parts=text.split()
        if len(parts)<4 or int(parts[0])!=pid:return dict(state='unknown',detail=text)
        if int(parts[2])!=group:return dict(state='original_identity_gone',detail=text)
        return dict(state='zombie' if parts[3].startswith('Z') else 'running',detail=text)
    except (OSError,ValueError,subprocess.TimeoutExpired) as exc:
        return dict(state='unknown',detail=f'{type(exc).__name__}: {exc}')

def stopped(state):return state['state'] in {'absent','original_identity_gone','zombie'}

class OwnedSignals:
    def __init__(self, process, root, leaf, token):
        self.process=process;self.root=root;self.leaf=leaf;self.pinned=True;self.events=[]
        if (root['token']!=token or leaf['token']!=token or root['pid']!=process.pid
            or root['pid']<=1 or root['pid']==os.getpgrp()
            or root['pgid']!=process.pid or root['sid']!=process.pid
            or leaf['ppid']!=process.pid or leaf['pgid']!=process.pid
            or leaf['sid']!=process.pid or root['uid']!=os.getuid() or leaf['uid']!=os.getuid()):
            raise RuntimeError('Fixture is not the expected owned isolated session; refusing all signals.')

    def guard(self):
        # No wait()/poll() is allowed until all test signals finish: an unreaped
        # direct child pins the root PID, preventing reuse during legacy probes.
        if not self.pinned or self.process.returncode is not None:
            raise RuntimeError('Root PID is no longer pinned; refusing further signals.')

    def group(self, sig):
        self.guard();os.killpg(self.root['pid'],sig)

    def root_pid(self, sig):
        self.guard();os.kill(self.root['pid'],sig)

    def leaf_pid(self, sig):
        self.guard()
        if time.monotonic()>self.root['deadline_monotonic']-1:
            raise RuntimeError('Near fixture expiry; refusing direct descendant signalling.')
        if os.getpgid(self.leaf['pid'])!=self.root['pid'] or os.getsid(self.leaf['pid'])!=self.root['pid']:
            raise RuntimeError('Descendant no longer belongs to the owned session.')
        os.kill(self.leaf['pid'],sig)

    def attempt(self, label, action):
        entry=dict(action=label,time_monotonic=time.monotonic())
        try:action();entry['result']='sent_or_completed'
        except Exception as exc:
            entry.update(result='error',type=type(exc).__name__,errno=getattr(exc,'errno',None),message=str(exc))
        self.events.append(entry)

class PinnedProcess:
    """Force the asynchronous-exit window safely for installed helper tests."""
    def __init__(self, owned):self.owned=owned;self.pid=owned.root['pid']
    def poll(self):return None  # Deliberately not reaping the root between stop calls.
    def kill(self):self.owned.root_pid(signal.SIGKILL)

def run_actions(method, owned, folder, package):
    if method in {'group_kill_once','thread_group_kill_once','qt_thread_group_kill_once'}:
        owned.attempt('group SIGKILL once',lambda:owned.group(signal.SIGKILL))
    elif method=='legacy_repeat_kill':
        # Pinned PID: safe reproduction of the former repeated stop calls.
        for i in range(2):
            owned.attempt(f'legacy group SIGKILL {i+1}',lambda:owned.group(signal.SIGKILL))
            owned.attempt(f'legacy direct root SIGKILL {i+1}',lambda:owned.root_pid(signal.SIGKILL))
    elif method=='term_then_kill':
        owned.attempt('group SIGTERM',lambda:owned.group(signal.SIGTERM))
        time.sleep(.3)
        states=[process_state(x['pid'],owned.root['pid']) for x in [owned.root,owned.leaf]]
        if not all(stopped(s) for s in states):
            owned.attempt('group SIGKILL after grace interval',lambda:owned.group(signal.SIGKILL))
    elif method=='direct_known_pids':
        owned.attempt('owned known descendant SIGKILL',lambda:owned.leaf_pid(signal.SIGKILL))
        owned.attempt('owned root SIGKILL',lambda:owned.root_pid(signal.SIGKILL))
    elif method=='cooperative_stop':
        owned.attempt('write fixture-only STOP file',lambda:(folder/'STOP').touch())
    elif method in {'installed_gui_repeat','installed_pipeline_repeat'}:
        relative=('MultiAxisPrinting-dev/src/utils/processTree.py' if method=='installed_gui_repeat'
                  else 'external_projected_pipeline/process_tree.py')
        source=package/relative
        spec=importlib.util.spec_from_file_location('owned_process_helper_probe',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        tree=module.ProcessTree(PinnedProcess(owned))
        owned.events.append(dict(action='helper source',path=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
            idempotence_flag_present=hasattr(tree,'_posix_stop_sent'),result='metadata',
            note='Pinned Popen proxy forces pending-exit status for both stop calls; no root PID reuse.'))
        # Only the reviewed helper interface, no application/job imports.
        for i in range(2):owned.attempt(f'installed helper stop {i+1}',tree.stop)
    else:raise ValueError(method)

def one_case(method, folder, package):
    token=uuid.uuid4().hex;record=dict(method=method,token=token,status='error')
    process=None;owned=None
    try:
        process=subprocess.Popen([sys.executable,'-I','-B',str(SCRIPT),'--_fixture','root',
            '--output',str(folder),'--_token',token],start_new_session=True,
            stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        root=read_ready(folder,'root',token);leaf=read_ready(folder,'leaf',token)
        owned=OwnedSignals(process,root,leaf,token)
        record.update(root=root,leaf=leaf,caller=identity(token))
        run_actions(method,owned,folder,package)
        # Measure the tested method BEFORE cooperative cleanup is requested.
        deadline=time.monotonic()+.8
        while True:
            states=dict(root=process_state(root['pid'],root['pid']),leaf=process_state(leaf['pid'],root['pid']))
            if all(stopped(s) for s in states.values()) or time.monotonic()>=deadline:break
            time.sleep(.04)
        record['method_snapshot']=states
        effective=all(stopped(s) for s in states.values())
        errors=[e for e in owned.events if e['result']=='error']
        record['status']=('clean_success' if not errors else 'terminated_with_signal_error') if effective else 'termination_not_verified'
        record['events']=owned.events
    except Exception as exc:
        record.update(error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
    finally:
        # Cleanup uses cooperation and independent fixture expiry, not broad kills
        # or signals to PIDs whose identities may no longer be pinned.
        (folder/'STOP').touch()
        if owned is not None:owned.pinned=False
        if process is not None:
            try:record['root_returncode']=process.wait(timeout=TTL+3)
            except subprocess.TimeoutExpired:record['cleanup_error']='Root did not exit within fixture bound; no unrelated processes signalled.'
        if owned is not None:
            deadline=time.monotonic()+2
            while True:
                state=process_state(owned.leaf['pid'],owned.root['pid'])
                if stopped(state) or time.monotonic()>=deadline:break
                time.sleep(.05)
            record['leaf_after_cleanup']=state
            if not stopped(state):record['cleanup_warning']='Descendant termination not verified; independent fixture expiry remains active.'
    write_json(folder/'result.json',record)
    return record

def probe(method,folder,package):
    if method=='thread_group_kill_once':
        result=[]
        thread=threading.Thread(target=lambda:result.append(one_case(method,folder,package)),daemon=True)
        thread.start();thread.join(TTL+5)
        if thread.is_alive():raise TimeoutError('Thread probe exceeded its bound')
    elif method=='qt_thread_group_kill_once':
        from PyQt5.QtCore import QCoreApplication,QThread
        app=QCoreApplication([])
        class Worker(QThread):
            def run(self):one_case(method,folder,package)
        worker=Worker();worker.start()
        if not worker.wait(int((TTL+5)*1000)):
            # The outer controller terminates this isolated probe if needed.
            raise TimeoutError('Qt probe exceeded its bound')
    else:one_case(method,folder,package)

def recommendations(records):
    groups={}
    for row in records:groups.setdefault(row['method'],[]).append(row)
    clean={name for name,rows in groups.items() if all(r.get('status')=='clean_success' for r in rows)}
    notes=[]
    if 'group_kill_once' in clean:
        notes.append('One group SIGKILL consistently stopped both fixture processes.')
        if 'legacy_repeat_kill' in groups and any(r.get('status')=='terminated_with_signal_error' for r in groups['legacy_repeat_kill']):
            notes.append('Repeated signalling raised an error after termination: supports the idempotent-stop workaround.')
        for name in ['installed_gui_repeat','installed_pipeline_repeat']:
            if name in groups:notes.append(name+(': passed all repeats.' if name in clean else ': still needs investigation; inspect its events/source hash.'))
    elif 'term_then_kill' in clean:
        notes.append('TERM/grace/escalation is a candidate; validate it against real application workers before adoption.')
    if 'direct_known_pids' in clean and 'group_kill_once' not in clean:
        notes.append('Direct signalling worked for the two owned PIDs. A production alternative needs reliable descendant tracking and identity checks; do not use broad pkill commands.')
    if 'cooperative_stop' in clean:
        notes.append('Fixture cooperation works. Real workers would need explicit cancellation polling; this is not an existing application stop-file feature.')
    if 'group_kill_once' in clean:
        for name in ['thread_group_kill_once','qt_thread_group_kill_once']:
            if name in groups and name not in clean:notes.append(name+' differed from main-thread behaviour; inspect thread-context errors.')
    if not notes:notes.append('No reliable workaround established; inspect errors and cleanup states. Do not infer success from stable heartbeat files alone.')
    notes.append('These are bounded synthetic probes, not proof for every real process tree; no application settings were changed.')
    return notes

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('mac_cancel_diagnostics_01'))
    parser.add_argument('--package',type=Path,help='Optional existing package root, to test its two process helpers.')
    parser.add_argument('--repeats',type=int,choices=range(1,6),default=2)
    parser.add_argument('--no-qt',action='store_true',help='Skip optional Qt-thread probe.')
    parser.add_argument('--_fixture',choices=['root','leaf'],help=argparse.SUPPRESS)
    parser.add_argument('--_token',help=argparse.SUPPRESS)
    parser.add_argument('--_probe',help=argparse.SUPPRESS)
    args=parser.parse_args()
    if args._fixture:return fixture(args._fixture,args.output,args._token)
    if args._probe:probe(args._probe,args.output,args.package);return 0
    if sys.platform not in {'darwin','linux'}:parser.error('Run process-group diagnostics on macOS/Linux, not Windows. No processes started.')
    folder=args.output.expanduser().resolve();folder.mkdir(parents=True,exist_ok=False)
    package=args.package.expanduser().resolve() if args.package else None
    methods=list(METHODS);skipped=[]
    if not args.no_qt and importlib.util.find_spec('PyQt5') is not None:methods.append('qt_thread_group_kill_once')
    else:skipped.append('Qt-thread probe: PyQt5 unavailable or --no-qt selected')
    if package:
        for method,relative in [('installed_gui_repeat','MultiAxisPrinting-dev/src/utils/processTree.py'),
                                ('installed_pipeline_repeat','external_projected_pipeline/process_tree.py')]:
            if (package/relative).is_file():methods.append(method)
            else:skipped.append(method+': helper file not found')
    records=[]
    for repetition in range(1,args.repeats+1):
        for method in methods:
            case=folder/f'{repetition:02}_{method}';case.mkdir()
            command=[sys.executable,'-I','-B',str(SCRIPT),'--_probe',method,'--output',str(case)]
            if package:command+=['--package',str(package)]
            print(f'[{repetition}/{args.repeats}] {method}',flush=True)
            started=time.monotonic()
            with (case/'probe.log').open('w') as log:
                process=subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT)
                try:code=process.wait(timeout=TTL+9)
                except subprocess.TimeoutExpired:
                    # This Popen is our direct diagnostic controller only.
                    process.kill();process.wait(timeout=3);code=-999
            path=case/'result.json'
            row=json.loads(path.read_text()) if path.exists() else dict(method=method,status='probe_failed',detail='See probe.log; fixture lifetime is bounded independently.')
            row.update(repetition=repetition,controller_returncode=code,wall_seconds=time.monotonic()-started)
            if code!=0:row['status']='probe_failed'
            records.append(row)
            write_json(folder/'partial_results.json',records)
    report=dict(platform=platform.platform(),python=sys.executable,architecture=platform.machine(),
                script_sha256=hashlib.sha256(SCRIPT.read_bytes()).hexdigest(),fixture_lifetime_seconds=TTL,
                package=str(package) if package else None,records=records,skipped=skipped,
                recommendations=recommendations(records),scope='Owned synthetic processes only. No app edits, production jobs, root privileges or security changes.')
    write_json(folder/'report.json',report)
    lines=['# Mac/Linux cancellation diagnostic','',report['scope'],'',f'Host: {report["platform"]}',
           '', '| Case | Repeat | Outcome | Seconds |','|---|---:|---|---:|']
    lines += [f'| {r["method"]} | {r["repetition"]} | {r["status"]} | {r["wall_seconds"]:.2f} |' for r in records]
    lines+=['','## Interpretation','']+['- '+n for n in report['recommendations']]
    lines+=['','## Skipped','']+['- '+n for n in skipped]
    (folder/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print('Report: '+str(folder/'REPORT.md'))
    return 0

if __name__=='__main__':raise SystemExit(main())
