"""Learn price-span endings from labeled examples; preserve original text."""
from solve import *
from collections import defaultdict,Counter
from itertools import product

# Restrict the alternatives to spans that look like a single monetary amount,
# excluding unrelated lexical extensions ('ток', 'в', 'за').
MONEY=re.compile(r"(?:\d|\s|[.,₽$€'’@]|(?:руб(?:л(?:ей|я|ь|и|е|ев)?)?|р|тыс(?:яч(?:а|и)?)?|тыщ\w*|тр|т|к|k|млн|мл|м|мил(?:лион\w*)?|лям\w*|лимон\w*|доллар\w*|евро))+",re.I)
def form(s,level):
    s=s.lower().replace('ё','е')
    if level==0:return re.sub(r'\d','0',s)
    if level==1:return re.sub(r'\d+','0',s)
    if level==2:return re.sub(r"\d+(?:[ .,']\d+)*","0",s)
    raise ValueError(level)

def lookup(meta):
    # For each chat and message start, list plausible alternatives.
    d={}
    for key,g in meta.groupby(['ri','mi','a'],sort=False):
        g=g[g.x.map(lambda s:bool(re.search(r'\d',s) and MONEY.fullmatch(s)))]
        if not len(g):continue
        u=g.sort_values('b')
        longest=u.iloc[-1].x
        d[key]=(longest,{r.x:r.Index for r in u.itertuples()})
    return d

def train_counts(df,meta,d):
    counts=defaultdict(Counter); seen=set()
    for r in meta.itertuples():
        if r.x!=df.target[r.ri] or (r.ri,r.mi,r.a) not in d:continue
        long,variants=d[(r.ri,r.mi,r.a)]
        if r.x not in variants or len(variants)<2:continue
        v=df.vertical[r.ri]
        for level in range(3):
            f=form(long,level); g=form(r.x,level)
            for vert in [v,'ALL']:
                k=(vert,level,f,g,r.ri)
                if k not in seen:
                    counts[(vert,level,f)][g]+=1;seen.add(k)
    return counts

def proposals(df,meta,scores,d,counts,pred):
    meta=meta.assign(score=scores);prop={}
    for i,g in meta.groupby('ri'):
        if pred[i]=='NONE':continue
        g=g[g.x==pred[i]]
        if g.empty:continue
        r=g.loc[g.score.idxmax()];key=(int(r.ri),int(r.mi),int(r.a))
        if key not in d:continue
        long,variants=d[key]
        if pred[i] not in variants or len(variants)<2:continue
        v=df.vertical[i]
        for level in range(3):
            f=form(long,level)
            opts=counts[(v,level,f)] or counts[('ALL',level,f)]
            n=sum(opts.values())
            old=form(pred[i],level)
            if not n:continue
            new,c=opts.most_common(1)[0]
            if old==new:continue
            variants_=sorted([x for x in variants if form(x,level)==new],key=lambda x:abs(len(x)-len(pred[i])))
            if not variants_:continue
            new_s=variants_[0]
            p=c/n;od=opts.get(old,0)/n;score_gap=r.score-meta.loc[variants[new_s],'score']
            prop.setdefault(i,[]).append((new_s,n,p,od,score_gap,level))
    return prop

def apply(pred,props,mincount,prob,gap):
    out=pred.copy()
    for i,opts in props.items():
        for new,n,p,od,d,k in opts:
            if n>=mincount and p>=prob and p-od>=.35 and d<=gap:
                out[i]=new;break
    return out

def main():
    tr,va,te=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]
    mt,mv,me=[pickle.load(open('features_'+n+'.pkl','rb'))[3] for n in ['train','val','test']]
    dt,dv,de=[lookup(m) for m in [mt,mv,me]]
    counts=train_counts(tr,mt,dt)
    path='extra_selected.pkl' if os.path.exists('extra_selected.pkl') else 'selected_scores.pkl'
    se,sv,th,sel=pickle.load(open(path,'rb'))
    _,pv,_=evaluate(va,mv,sv,th,True);pe,_=evaluate(te,me,se,th)
    props=proposals(va,mv,sv,dv,counts,pv);prope=proposals(te,me,se,de,counts,pe)
    baseline=macro_f1(dict(zip(va.chat_id,pv)),va,True)
    print('baseline',baseline)
    finalv=pv.copy();finale=pe.copy();opts={}
    for cat in va.vertical.unique():
        ix=va.vertical==cat;ixe=te.vertical==cat
        best=baseline[1][cat];best_params=None
        for n,p,gap in product([3,5,8,12,20],[.7,.8,.9,.95],[.3,.7,1.2,2.]):
            q=apply(pv,props,n,p,gap);score=macro_f1(dict(zip(va.chat_id[ix],q[ix])),va[ix],True)[0]
            if score>best+1e-9:best=score;best_params=(n,p,gap)
        if best_params:
            q=apply(pv,props,*best_params);qe=apply(pe,prope,*best_params)
            finalv[ix]=q[ix];finale[ixe]=qe[ixe];opts[cat]=best_params
            print(cat,'params',best_params,'val',best,'changes',sum(q[ix]!=pv[ix]),'test changes',sum(qe[ixe]!=pe[ixe]))
        else:print(cat,'No improvement on val')
    print('Boundary',macro_f1(dict(zip(va.chat_id,finalv)),va,True),opts)
    pd.DataFrame({'chat_id':te.chat_id,'target_price':finale}).to_csv('results/answer_v3_boundary.csv',index=False)
    pd.DataFrame({'chat_id':va.chat_id,'target_price':finalv}).to_csv('results/val_predictions_v3.csv',index=False)
    pickle.dump((opts,finalv,finale),open('boundary_result.pkl','wb'))
if __name__=='__main__':main()
