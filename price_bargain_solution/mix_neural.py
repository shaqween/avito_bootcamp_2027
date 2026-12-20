"""Mix existing neural candidate scores (JSON from train_neural.py) with CPU scores.
Fit mixture weights and intercept by vertical on val only.
"""
import argparse,json,pickle
import numpy as np
import pandas as pd
from pathlib import Path
from evalf import macro_f1

def load(n):
    return pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False)

def candidate_matrix(df,meta,scores,thresholds,neural):
    records=[]; old={}; old_texts={}
    for m,z in zip(meta.itertuples(),scores):
        k=(m.ri,m.x)
        old[k]=max(old.get(k,-999),float(z)-thresholds[df.vertical[m.ri]])
        old_texts.setdefault(m.ri,set()).add(m.x)
    for i,r in enumerate(df.itertuples()):
        probs=neural.get(r.chat_id)
        if probs is None:raise ValueError('Neural predictions missing chat_id '+r.chat_id)
        n={}
        for span,z,mi in probs['cands']:
            if span and span.strip()==span:
                n[span]=max(n.get(span,-999),float(z)-float(probs['none']))
        valid={m['text'] for m in json.loads(r.payload) if not m['side'] and m.get('text')}
        for span in set(n)|old_texts.get(i,set()):
            if any(span in text for text in valid):
                records.append((i,span,old.get((i,span),-8.),n.get(span,-8.)))
    return pd.DataFrame(records,columns=['ri','x','old','neural'])

def best(df,mat,weight,scale,bias):
    s=(1-weight)*mat.old.to_numpy()+weight*scale*mat.neural.to_numpy()
    m=mat.assign(s=s);top=m.loc[m.groupby('ri').s.idxmax()]
    p=np.full(len(df),'NONE',dtype=object);q=top[top.s>bias]
    p[q.ri]=q.x
    return p

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val',required=True);parser.add_argument('--test',required=True)
    parser.add_argument('--scores',default='rules_selected.pkl')
    args=parser.parse_args()
    va,te=load('val'),load('test');es,vs,th,_=pickle.load(open(args.scores,'rb'))
    mv=pickle.load(open('features_val.pkl','rb'))[3];me=pickle.load(open('features_test.pkl','rb'))[3]
    with open(args.val,encoding='utf-8') as f:jv=json.load(f)
    with open(args.test,encoding='utf-8') as f:je=json.load(f)
    av=candidate_matrix(va,mv,vs,th,jv);ae=candidate_matrix(te,me,es,th,je)
    opts={};out=np.full(len(te),'NONE',object);vp=np.full(len(va),'NONE',object)
    for cat in va.vertical.unique():
        ix=va.vertical==cat;ie=te.vertical==cat
        vm=av[av.ri.isin(va.index[ix])];em=ae[ae.ri.isin(te.index[ie])]
        bestval=-1.;sel=None
        # Per-vertical mix allows exactly zero neural weight, especially in Services.
        for w in [0,.15,.3,.45,.6,.8,1]:
            for scale in [0.5,1,2]:
                for bias in [-1.,-.5,0.,.5,1.]:
                    p=best(va,vm,w,scale,bias)
                    f1=macro_f1(dict(zip(va.chat_id[ix],p[ix])),va[ix],True)[0]
                    if f1>bestval+1e-10:bestval=f1;sel=(w,scale,bias)
        vp[ix]=best(va,vm,*sel)[ix];out[ie]=best(te,em,*sel)[ie];opts[cat]={'weight':sel[0],'scale':sel[1],'threshold':sel[2],'val_f1':bestval}
    print(opts);print(macro_f1(dict(zip(va.chat_id,vp)),va,True))
    Path('results').mkdir(exist_ok=True)
    pd.DataFrame({'chat_id':te.chat_id,'target_price':out}).to_csv('results/answer_neural_mix.csv',index=False)
    (Path('results')/'neural_mix_metrics.json').write_text(json.dumps(opts,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
