from solve import *
def best_scores(df,meta,scores):
    best=meta.assign(score=scores).sort_values('score').drop_duplicates('ri',keep='last')
    pr=np.full(len(df),'NONE',dtype=object);conf=np.full(len(df),-999.)
    pr[best.ri]=best.x;conf[best.ri]=best.score
    return pr,conf
def get_thresholds(df,meta,scores,details=True):
    pred,conf=best_scores(df,meta,scores); res={}; thresholds={}
    for v in df.vertical.unique():
        mask=(df.vertical==v).to_numpy()
        t=df.target.to_numpy()[mask]; p=pred[mask]; c=conf[mask]
        T=(t!='NONE').sum()
        vals=[]
        for h in np.arange(-4,2.01,.05):
            P=(c>h).sum(); C=((p==t)&(c>h)&(t!='NONE')).sum()
            vals.append((2*C/(P+T),h))
        vals.sort(reverse=True)
        top=vals[0][0]
        close=[x[1] for x in vals if x[0]>=top-.0025]
        thr=float(np.median(close))
        thresholds[v]=thr;res[v]=2*((p==t)&(c>thr)&(t!='NONE')).sum()/((c>thr).sum()+T)
    if details:print(res, np.mean(list(res.values())),thresholds)
    return thresholds,res
if __name__=='__main__':
    v=pd.read_csv('upload/val.csv',dtype=str,keep_default_na=False)
    mv=pickle.load(open('features_val.pkl','rb'))[3]
    vs,es=pickle.load(open('quick_scores.pkl','rb'))
    for s in vs:get_thresholds(v,mv,s)
    p=vs[0];th,res=get_thresholds(v,mv,p)
    _,pr,conf=evaluate(v,mv,p,th,True)
    d=v.assign(pred=pr,conf=conf)
    err=d[d.target!=d.pred]
    for cat in ['Services','Realty']:
        print('\n###',cat,len(err[err.vertical==cat]))
        for r in err[err.vertical==cat].sort_values('conf',ascending=False).head(65).itertuples():
            print(r.chat_id, 'gold',repr(r.target),'pred',repr(r.pred),'logit',round(r.conf,2))
            ms=json.loads(r.payload); print(' | '.join(('S:' if m['side'] else 'B:')+str(m['text']) for m in ms)[:600].replace('\n',' '))
