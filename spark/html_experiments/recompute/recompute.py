import json, glob, os, statistics as st
from scipy.stats import binomtest
R='/fs/gamma-projects/FFD3D/Junhui/spark_research/results'
def load(d):
    td=json.load(open(d+'/goal.json'))['perturbations']['task']['task_details'][0]
    off=td['trial_offset']
    return {off+i:(t,(td['trial_meta'][i] if i<len(td['trial_meta']) else {})) for i,t in enumerate(td['trials'])}
def arm(base,tasks=range(10),chunks=False):
    out={}
    for t in tasks:
        e={}
        dirs=sorted(glob.glob(f'{base}/task{t}_c*')) if chunks else [f'{base}/task{t}']
        for d in dirs:
            if os.path.exists(d+'/goal.json'): e.update(load(d))
        out[t]=e
    return out
def summ(name,a):
    tot=0; n=0; calls=[];wall=[];steps=[];hz=0
    per=[]
    for t,e in a.items():
        s=sum(v[0] for v in e.values()); tot+=s; n+=len(e); per.append(f't{t} {s}/{len(e)} states {min(e) if e else None}-{max(e) if e else None}')
        for _,m in e.values():
            if 'n_llm_calls' in m: calls.append(m['n_llm_calls'])
            if 't_wall_s' in m: wall.append(m['t_wall_s'])
            if 'sim_steps' in m: steps.append(m['sim_steps']); hz+= m['sim_steps']>=1990
    print(f'== {name}: {tot}/{n}'); print('  '+'; '.join(per))
    f=lambda x: f'mean {st.mean(x):.2f} median {st.median(x):.1f} (n={len(x)})' if x else 'absent'
    print('  llm_calls',f(calls)); print('  wall_s',f(wall)); print('  sim_steps',f(steps),'>=1990:',hz)
    return a
def paired(a,b,na,nb):
    ao=bo=0; det=[]
    for t in a:
        x=y=0
        for s in a[t]:
            if s in b[t]:
                if a[t][s][0] and not b[t][s][0]: x+=1
                if b[t][s][0] and not a[t][s][0]: y+=1; det.append((t,s))
        ao+=x; bo+=y; print(f'  t{t}: {na}-only {x}, {nb}-only {y}')
    p=binomtest(ao,ao+bo,0.5).pvalue if ao+bo else 1
    print(f'  TOTAL {na}-only {ao}, {nb}-only {bo}; exact two-sided sign test p={p:.3g}; {nb}-only episodes {det}')
import sys
which=sys.argv[1]
if which=='r3':
    v=summ('voxposer',arm(R+'/round3/baseline_voxposer',chunks=True))
    s=summ('spark_b0',arm(R+'/round3/baseline_spark')); o=summ('ours',arm(R+'/round3/ours'))
    print('ours vs spark'); paired(o,s,'ours','spark')
    print('voxposer vs spark'); paired(v,s,'vox','spark')
    # voxposer extra health
    ex=0;reuse=0;raised=0
    for t in v:
        for _,m in v[t].values():
            ex+= bool(m.get('policy_error')); ds=m.get('detect_stats',{}); reuse+=ds.get('detect_miss_reused',0); raised+=ds.get('detect_miss_raised',0)
    print('vox policy_error',ex,'detect reuse',reuse,'raised',raised)
elif which=='r2':
    arms={k:arm(R+'/round2/final/'+k) for k in ['b0','push','r1','all','place','iou','pobj','hgt']}
    for k,a in arms.items():
        a={t:e for t,e in a.items() if e}; arms[k]=a
        print(k, sum(sum(v[0] for v in e.values()) for e in a.values()),'/',sum(len(e) for e in a.values()),{t:sum(v[0] for v in e.values()) for t,e in a.items()})
    ht=list(arms['hgt'].keys()); print('hgt tasks',ht,'place on same tasks', sum(sum(v[0] for v in arms['place'][t].values()) for t in ht),'/',sum(len(arms['place'][t]) for t in ht))
    for k in arms:
        if k!='b0': print('paired',k,'vs b0'); paired({t:arms[k][t] for t in arms[k]},arms['b0'],k,'b0')
elif which=='r1':
    for k in ['b0','place','iou','both']:
        a={t:e for t,e in arm(R+'/sprint16_official/'+k).items() if e}
        print(k, sum(sum(v[0] for v in e.values()) for e in a.values()),'/',sum(len(e) for e in a.values()),{t:sum(v[0] for v in e.values()) for t,e in a.items()}, 'states', sorted({s for e in a.values() for s in e})[:1], sorted({s for e in a.values() for s in e})[-1:])
