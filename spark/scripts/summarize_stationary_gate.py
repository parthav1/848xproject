"""Score the prospectively frozen stationary gate separately from the motivating experiment."""
from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
import sqlite3

from summarize_moving_destination import summarize


ROOT = Path('results/moving-destination/motion-gate')
MANIFEST = Path(__file__).resolve().parents[1]/'configs/moving_gate_tasks.json'
ARMS = ['stale','native','gated']


def audit(root: Path, manifest: Path, ledger: Path) -> dict:
    s = summarize(root,manifest,'confirm',ARMS)
    folder = root/'confirm'
    trials = list(csv.DictReader((folder/'episodes.csv').open()))
    recorded = { (t['case'],t['condition'],t['arm']): json.loads(Path(t['path']).read_text()) for t in trials}
    cases = [f"confirm/{i['data_suite']}-t{i['task_id']}/s{state}"
             for i in json.loads(manifest.read_text())['cases'] for state in i['evaluation_states']]
    tags = {'spark-moving-v1/'+case+'/' for case in cases}
    by_arm, paired, decisions, details = {}, [], {}, []
    for arm in ARMS:
        rr = [d for (case,cond,a),d in recorded.items() if a==arm]
        by_arm[arm] = dict(assigned=2*len(cases),completed=len(rr),successes=sum(x['success'] for x in rr))
    for baseline in ('stale','native'):
        ww = ll = same = diff_cases = 0
        for case in cases:
            delta = 0
            for cond in ('shift','pause'):
                g,b = recorded.get((case,cond,'gated')),recorded.get((case,cond,baseline))
                if g is None or b is None: continue
                diff = int(g['success'])-int(b['success'])
                delta += diff
                ww+=diff>0; ll+=diff<0; same+=diff==0
            diff_cases += delta!=0
        paired.append(dict(arm='gated',baseline=baseline,paired_assignments=ww+ll+same,
                           gained=ww,lost=ll,tied=same,net=ww-ll,
                           cases_with_net_difference_across_conditions=diff_cases))
    for cond in ('shift','pause'):
        selected,abstained,matched,mismatches = Counter(),0,0,0
        for case in cases:
            g = recorded.get((case,cond,'gated'))
            if not g: continue
            pol = g['policy']
            if not g['scene']['triggered']:
                selected['never reached']+=1
                continue
            choice=pol['selected_behavior']
            selected[choice]+=1
            abstained+=bool(pol.get('abstained'))
            b=recorded.get((case,cond,choice))
            if b is not None:
                matched+=1
                mismatches+=bool(g['success'])!=bool(b['success'])
            details.append(dict(case=case,condition=cond,choice=choice,abstained=pol.get('abstained'),
                                estimated_delta_m=pol.get('estimated_delta_m'),threshold_cm=pol['threshold_cm'],
                                success=g['success'],selected_control_success=None if b is None else b['success']))
        decisions[cond]=dict(counts=dict(selected),abstained=abstained,selected_control_compared=matched,
                             selected_control_outcome_mismatches=mismatches)
    money=Counter()
    if ledger is not None:
        with sqlite3.connect(ledger.resolve().as_uri()+'?mode=ro',uri=True) as db:
            db.row_factory=sqlite3.Row
            receipts=[dict(r) for r in db.execute("SELECT id,run,episode,model,state,amount_nano,response_id FROM calls WHERE run LIKE 'spark-moving-v1/confirm/%' ORDER BY id")
                      if any(r['run'].startswith(tag) for tag in tags)]
        for r in receipts:
            money[r['state']]+=r['amount_nano']
        with (root/'frontier-receipts.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=['id','run','episode','model','state','amount_nano','response_id'])
            w.writeheader(); w.writerows(receipts)
    else:
        receipts=[]
    primary=dict(primary_metric='official terminal success over 20 initial configurations × two balanced conditions',
                 assigned=s['assigned'],completed=s['completed'],source='fresh official states 30–34',
                 overall_by_arm=by_arm,paired_vs_gate_controls=paired,
                 gate_decisions=decisions,decisions=details,case_audit=s['cases_with_mismatch'],
                 billed_requests=len(receipts),by_billing_status_usd={k:v/1e9 for k,v in money.items()})
    (root/'primary.json').write_text(json.dumps(primary,indent=2,allow_nan=False)+'\n')
    return primary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--manifest',type=Path,default=MANIFEST)
    p.add_argument('--ledger',type=Path)
    p.add_argument('--require-complete',action='store_true')
    args=p.parse_args(); s=audit(args.root,args.manifest,args.ledger)
    print(f"Motion gate: {s['completed']}/{s['assigned']}")
    if args.require_complete and s['completed'] != s['assigned']:
        p.exit(1,'Incomplete motion-gate episodes.\n')


if __name__ == '__main__':
    main()
