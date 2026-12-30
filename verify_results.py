"""Recompute published metrics from archived predictions; standard library only."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def label(s):
    s=s.strip().lower().rstrip('.!。！').strip()
    return s if s in ('yes','no') else 'invalid'
def require(condition, message):
    if not condition: raise ValueError(message)

def verify(root):
    checks=read(root/'original_files.sha256.json')
    for name, expected in checks.items():
        p=root/name
        require(p.is_file(), 'Missing preserved file: '+name)
        require(hashlib.sha256(p.read_bytes()).hexdigest()==expected,'Preserved file changed: '+name)
    result=root/'results'
    tests=[('feedback','test_v2_20261229_185236'),('no_feedback','test_no_feedback_20261229_191817')]
    stages=[]; initial_ids=None
    for mode,folder in tests:
        folder=result/folder
        manifest=read(folder/'test_manifest.json')
        ids=[r['id'] for r in manifest]
        require(len(ids)==len(set(ids))==200,'Invalid test manifest')
        before=read(folder/'initial_test.json'); after=read(folder/'final_test.json')
        baseline=before['records']; final=after['records']
        require([r['id'] for r in baseline]==ids==[r['id'] for r in final],'Sample order mismatch')
        if initial_ids is None: initial_ids=baseline
        else: require(baseline==initial_ids,'Reused baseline differs')
        for name,predictions in [('fixed' if mode=='feedback' else 'fixed_reused',before),(mode,after)]:
            rows=predictions['records']; n=len(rows)
            require(predictions['complete'] is True,'Incomplete predictions')
            for r,m in zip(rows,manifest):
                require(r['reference']==m['answer'],'Reference mismatch')
                require(label(r['output'])==r['prediction'],'Stored label mismatch')
            first=sum(label(r['initial'])==r['reference'] for r in rows)
            correct=sum(r['prediction']==r['reference'] for r in rows)
            require(abs(correct/n-predictions['accuracy'])<1e-12,'Accuracy mismatch')
            stages.append({'method':name,'n':n,'first_correct':first,'final_correct':correct,
                'accuracy':correct/n,
                'revision_repairs':sum(label(r['initial'])!=r['reference'] and r['prediction']==r['reference'] for r in rows),
                'revision_damages':sum(label(r['initial'])==r['reference'] and r['prediction']!=r['reference'] for r in rows),
                'invalid':sum(r['prediction']=='invalid' for r in rows)})
        summary=read(folder/'test_summary.json')
        corrected=sum(a['prediction']!=a['reference'] and b['prediction']==b['reference'] for a,b in zip(baseline,final))
        regressed=sum(a['prediction']==a['reference'] and b['prediction']!=b['reference'] for a,b in zip(baseline,final))
        require(corrected==summary['corrected_count'] and regressed==summary['regressed_count'],'Paired summary mismatch')
    # Check actual search decisions and each score against prediction records.
    for name in ['pilot_v2_20261229_184853','no_feedback_20261229_190833']:
        folder=result/name; history=read(folder/'history.json')
        initial=read(folder/'initial_val.json'); score=initial['accuracy']
        for step in history:
            values=[]
            for i in range(1,3):
                v=read(folder/f"round_{step['round']}_candidate_{i}_val.json")
                calculated=sum(r['prediction']==r['reference'] for r in v['records'])/len(v['records'])
                require(calculated==v['accuracy'],'Candidate accuracy mismatch');values.append(calculated)
            require(values==step['candidate_scores'],'Candidate history mismatch')
            best=max(score,*values)
            require(step['accepted']==(best>score),'Acceptance rule mismatch')
            require(step['selected_score']==best and step['previous_score']==score,'Selection score mismatch')
            score=best
        require(score==read(folder/'summary.json')['final_val_accuracy'],'Final validation score mismatch')
    # Source syntax checks do not import torch or execute any experiment.
    for folder in ['engine','archive']:
        for p in (root/folder).glob('*.py'): compile(p.read_text(encoding='utf-8'),str(p),'exec')
    return [r for r in stages if r['method']!='fixed_reused']

def main():
    a=argparse.ArgumentParser();a.add_argument('--root',type=Path,default=ROOT)
    a.add_argument('--output',type=Path,default=ROOT/'verification');args=a.parse_args()
    rows=verify(args.root.resolve());args.output.mkdir(parents=True,exist_ok=True)
    (args.output/'summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    with (args.output/'summary.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for r in rows: print(f"{r['method']}: {r['final_correct']}/{r['n']} = {r['accuracy']:.2%}; revision repair/damage {r['revision_repairs']}/{r['revision_damages']}")
    print('PASS: preserved hashes, syntax, predictions, paired changes and search decisions. No model inference performed.')

if __name__=='__main__': main()
