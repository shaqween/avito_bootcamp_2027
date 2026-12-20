"""Consider a higher literal offer when strong purchase cues support it."""
from solve import *
from boundary import MONEY
from pathlib import Path

def amount(x):
    # Returns numeric interpretation and whether magnitude was explicitly written.
    val=num(x)
    explicit=bool(re.search(r'тыс|тыщ|млн|мил|лям|лимон|₽|руб|\d\s*(?:к|k|т|тр|р|м)\b',x,re.I)) or val>=10000
    return val,explicit
def compare(x,y,cat):
    a,ea=amount(x);b,eb=amount(y)
    # Infer common shorthand when one number is written in full.
    if a<=0 or b<=0:return None
    if not ea and eb and a<10000:
        a=min([a,a*1000,a*1000000],key=lambda z:abs(math.log(z/b)))
    elif ea and not eb and b<10000:
        b=min([b,b*1000,b*1000000],key=lambda z:abs(math.log(z/a)))
    elif not ea and not eb:
        if cat in ['Transport','Realty'] and min(a,b)<15 and max(a,b)>=100:
            if a<b:a*=1000
            else:b*=1000
        if min(a,b)<1000 and max(a,b)>=10000:
            if a<b:a*=1000
            else:b*=1000
    return a/b

def candidates(df,meta,scores,rule,pred):
    m=meta.assign(s=scores);out={}
    for i,g in m.groupby('ri'):
        if pred[i]=='NONE':continue
        cur=g[g.x==pred[i]].sort_values('s',ascending=False)
        if cur.empty:continue
        old=cur.iloc[0];valid=[]
        for r in g.itertuples():
            if not (rule[r.Index,0] or rule[r.Index,1] or rule[r.Index,2] or rule[r.Index,5]):continue
            if r.x==pred[i] or not MONEY.fullmatch(r.x) or r.x in pred[i] or pred[i] in r.x:continue
            if r.mi==old.mi and r.a<old.b and r.b>old.a:continue
            ratio=compare(r.x,pred[i],df.vertical[i])
            if ratio and 1.02<ratio<2.5:valid.append((r.x,ratio,float(old.s-r.s),r.s))
        if valid:out[i]=sorted(valid,key=lambda z:(z[1],z[3]),reverse=True)
    return out

def apply_raise(pred,c,maxgap,minscore):
    out=pred.copy()
    for i,z in c.items():
        for x,ratio,gap,score in z:
            if gap<=maxgap and score>=minscore:out[i]=x;break
    return out

def main():
    v,t=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['val','test']]
    mv,me=[pickle.load(open('features_'+n+'.pkl','rb'))[3] for n in ['val','test']]
    se,sv,th,_=pickle.load(open('special_selected.pkl','rb'))
    _,fv,fe=pickle.load(open('rules_features.pkl','rb'))
    base,pv,_=evaluate(v,mv,sv,th,True);pe,_=evaluate(t,me,se,th)
    cv=candidates(v,mv,sv,fv,pv);ce=candidates(t,me,se,fe,pe)
    params={};finv=pv.copy();fine=pe.copy()
    for cat in v.vertical.unique():
        ix=v.vertical==cat;ie=t.vertical==cat;best=base[1][cat]
        for gap in [.5,1.,1.5,2.,3.,4.]:
            for mn in [-3,-2,-1,0]:
                p=apply_raise(pv,cv,gap,mn)
                f=macro_f1(dict(zip(v.chat_id[ix],p[ix])),v[ix],True)[0]
                if f>best+1e-9:best=f;params[cat]=(gap,mn)
        if cat in params:
            finv[ix]=apply_raise(pv,cv,*params[cat])[ix]
            fine[ie]=apply_raise(pe,ce,*params[cat])[ie]
    print('max offer',macro_f1(dict(zip(v.chat_id,finv)),v,True),params)
    pd.DataFrame({'chat_id':v.chat_id,'target_price':finv}).to_csv('results/val_predictions_v3_max.csv',index=False)
    pd.DataFrame({'chat_id':t.chat_id,'target_price':fine}).to_csv('results/answer_v3_auto.csv',index=False)
    pickle.dump((params,finv,fine),open('max_offer_result.pkl','wb'))
if __name__=='__main__':main()
