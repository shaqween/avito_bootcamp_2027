"""Smoothed conditional boundary frequencies used as a soft score feature."""
from boundary import *
from pathlib import Path
def prior_features(meta,df,d,counts,alpha=3):
    out=np.zeros(len(meta),dtype=np.float32)
    for (ri,mi,a),(long,variants) in d.items():
        if len(variants)<2:continue
        cat=df.vertical.iloc[ri]
        for level in range(3):
            k=form(long,level)
            vc=counts[(cat,level,k)]
            allc=counts[('ALL',level,k)]
            n=sum(vc.values());nall=sum(allc.values())
            if n+nall<4:continue
            # Shrink vertical estimates toward global pattern frequency.
            numv={x:vc.get(form(x,level),0)+alpha*(allc.get(form(x,level),0)+.5)/(nall+.5*len(variants))+.25 for x in variants}
            # Ignore conflicts caused by collapsing different forms into the same key.
            if len({form(x,level) for x in variants})<len(variants):continue
            l=np.log(np.array(list(numv.values()))+1e-8);l-=l.max()
            for (x,idx),z in zip(variants.items(),l):
                out[idx]=z*min(1.,(n+nall)/12)
            break
    return out
def main():
    tr,va,te=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]
    mt,mv,me=[pickle.load(open('features_'+n+'.pkl','rb'))[3] for n in ['train','val','test']]
    sv, se=None,None
    se,sv,th,_=pickle.load(open('rules_selected.pkl','rb'))
    if Path('boundary_prior_features.pkl').exists():fv,fe=pickle.load(open('boundary_prior_features.pkl','rb'))
    else:
        counts=train_counts(tr,mt,lookup(mt))
        fv=prior_features(mv,va,lookup(mv),counts);fe=prior_features(me,te,lookup(me),counts)
        pickle.dump((fv,fe),open('boundary_prior_features.pkl','wb'))
    base=evaluate(va,mv,sv,th,True)[0];params={}
    zv=sv.copy();ze=se.copy()
    for cat,f in base[1].items():
        best=f
        for w in [.1,.2,.35,.5,.75,1.,1.5]:
            s=sv+w*fv; metric=evaluate(va,mv,s,th,True)[0][1][cat]
            if metric>best+1e-9:params[cat]=w;best=metric
        if cat in params:
            w=params[cat];idx=va.vertical.to_numpy()[mv.ri]==cat;ide=te.vertical.to_numpy()[me.ri]==cat
            zv[idx]=(sv+w*fv)[idx];ze[ide]=(se+w*fe)[ide]
    print('soft prior',evaluate(va,mv,zv,th,True)[0],params)
    pickle.dump((ze,zv,th,params),open('prior_selected.pkl','wb'))
    pred,_=evaluate(te,me,ze,th)
    pd.DataFrame({'chat_id':te.chat_id,'target_price':pred}).to_csv('results/answer_v3_prior.csv',index=False)
    _,pred,_=evaluate(va,mv,zv,th,True)
    pd.DataFrame({'chat_id':va.chat_id,'target_price':pred}).to_csv('results/val_predictions_v3_prior.csv',index=False)
if __name__=='__main__':main()
