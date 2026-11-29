"""Close optional work at a complete GPU fit, replicate one finalist and seal X-only choices.

This phase manager may invoke training and X-only replay. It has no scoring or final-label
step. Per-fit artifacts and the queue receipt distinguish time-limited work from complete sweeps.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time


def utc():
    return datetime.now(timezone.utc)


def write(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8')
    tmp.replace(path)


def run(root, cutoff):
    root=Path(root)
    receipt=root/'finish_manager.json'
    state=json.loads(receipt.read_text()) if receipt.exists() else {'started':utc().isoformat(),'steps':{}}
    if state.get('cutoff',cutoff.isoformat())!=cutoff.isoformat():
        raise ValueError('A previous finish run has a different cutoff')
    state['cutoff']=cutoff.isoformat()
    write(receipt,state)
    flag=root/'stop_development_after_current_fit'
    while utc()<cutoff and not flag.exists():
        time.sleep(min(12.,max(.05,(cutoff-utc()).total_seconds())))
    if not flag.exists():
        flag.write_text(f'{utc().isoformat()} Finish current fit then release the only GPU worker for final replication and refit.\n',
                        encoding='utf-8')
    # A phase with exit 0 may have honored the cutoff early. Always count actual scored folds.
    until=datetime.fromisoformat('2026-11-18T10:18:00+00:00')
    while True:
        q=json.loads((root/'development_queue.json').read_text())
        stages=q['stages']
        if any(v['status']=='error' for v in stages.values()):
            raise RuntimeError('Development GPU queue error')
        if stages.get('hurdle_wall_third_seed',{}).get('status')=='complete':
            break
        if utc()>until:
            raise RuntimeError('GPU release unconfirmed at deadline')
        time.sleep(8)
    inventory={}
    for group in ['cv','hurdle_cv','binary_cv','native_clock_cv','transfer_cv','set_teacher_cv','pair_rank_cv']:
        files=[f for f in (root/group).glob('*/*/scored.json') if json.loads(f.read_text())['cfg']['epochs']>=15]
        inventory[group]=len(files)
    write(root/'development_cutoff.json',dict(cutoff_utc=cutoff.isoformat(),recorded=utc().isoformat(),before_final_replication=inventory,
        note='Optional hurdle suites counted by actually finished scored folds; a zero process exit also allows a clean time-budget stop. CPU diagnostics continue independently.'))
    select_snapshot=root/'selection_promotion_snapshot'
    final_choice=root/'selection'
    evaluation=root/'final_march_april_v1'
    package='experiments.amplitude_trailing_v1.profit_sequence_'
    steps=[
        ('ranking_for_replication','select',['--name',select_snapshot.name],select_snapshot/'model_selection.json'),
        ('once_only_replication','promotion',['--selection',str(select_snapshot)],root/'late_replication'/'complete.json'),
        ('final_ranking','select',['--name',final_choice.name],final_choice/'model_selection.json'),
        ('schedule_ranking','transfer',['choose','--selection',str(final_choice)],root/'transfer_selection'/'portfolio_selection.json'),
        ('freeze','final',['freeze','--selection',str(final_choice),'--output',str(evaluation)],evaluation/'freeze.json'),
        ('reload','replay',['--output',str(evaluation),'--device','cuda'],evaluation/'x_only_replay_cuda.json')]
    for name,mod,args,done in steps:
        if done.is_file() and name in state['steps'] and state['steps'][name].get('exit_code')==0:
            continue
        # Existing independently completed artifacts take precedence when the supervisor restarted.
        if done.is_file():
            state['steps'][name]={'recovered_existing':True,'verified_exists':utc().isoformat(),'exit_code':0}
            write(receipt,state)
            continue
        cmd=[sys.executable,'-m',package+mod,*args,'--root',str(root)]
        state['steps'][name]={'began':utc().isoformat(),'argv':cmd}
        write(receipt,state)
        print('START',name,utc().isoformat(),flush=True)
        p=subprocess.run(cmd)
        state['steps'][name].update(finished=utc().isoformat(),exit_code=p.returncode)
        write(receipt,state)
        if p.returncode or not done.exists():
            raise RuntimeError('Step did not finish: '+name)
    state['finished']=utc().isoformat()
    write(receipt,state)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('research_results/amplitude_trailing_v1/profit_sequence_v1'))
    p.add_argument('--cutoff',default='2026-11-18T09:47:30+00:00')
    a=p.parse_args()
    run(a.root,datetime.fromisoformat(a.cutoff))
