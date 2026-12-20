"""Extra learned candidate ranker and dialog-level classifier.
All tuning on labeled validation. No test labels are used.
"""
from solve import *
from sklearn.linear_model import SGDClassifier
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.model_selection import GroupKFold
from scipy.sparse import vstack
from audit import get_thresholds
from pathlib import Path

def read():
    return [pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]

def text_doc(df):
    # Role-marked normalized text, highlighting numbers and price-related buyer context.
    for row in df.itertuples():
        ms=json.loads(row.payload)
        doc=[]; buyer=[]; seller=[]
        for msg in ms:
            txt=msg.get('text') or ''
            role='seller' if msg['side'] else 'buyer'
            q=norm(txt)
            q=q[:400]+' '+q[-400:] if len(q)>800 else q
            doc.append(role+' '+q+' endmessage ')
            if msg['side']:seller.append(q)
            else:buyer.append(q)
        yield row.vertical+' '+' '.join(doc)+' buyertext '+' '.join(buyer)+' sellertext '+' '.join(seller)

def chat_X(df):
    # Stateless hashing; no vocabulary trained on held-out or test examples.
    docs=list(text_doc(df))
    a=HashingVectorizer(n_features=2**18,ngram_range=(1,3),alternate_sign=False,token_pattern=r'(?u)\b\w+\b|#|[!?₽$%]',norm='l2',dtype=np.float32).transform(docs)
    b=HashingVectorizer(n_features=2**18,analyzer='char',ngram_range=(3,5),alternate_sign=False,norm='l2',dtype=np.float32).transform(docs)
    q=hstack([a,b],format='csr')
    return q

def pair_indices(meta,y,group_ids,seed):
    rg=np.random.default_rng(seed); p=[]; n=[]
    # Up to 8 negatives per positive chat: prefer overlapping and nearby spans.
    for ri,g in meta.iloc[group_ids].groupby('ri',sort=False):
        inds=g.index.to_numpy();pi=inds[y[inds]==1];ni=inds[y[inds]==0]
        if not len(pi) or not len(ni):continue
        for j in pi[:2]:
            r=meta.iloc[j];z=meta.iloc[ni]
            near=((z.mi==r.mi)*2+((z.mi==r.mi)&(z.a<r.b)&(z.b>r.a))*3).to_numpy()
            order=np.argsort(-(near+rg.random(len(ni))))
            choice=ni[order[:6]]
            if len(ni)>6:
                choice=np.unique(np.r_[choice,rg.choice(ni,min(3,len(ni)),replace=False)])
            p.extend([j]*len(choice));n.extend(choice)
    return np.array(p),np.array(n)

def rank_scores(X,D,y,meta,df,eval_sets):
    oof=np.zeros((len(y),2),dtype=np.float32);out=[[] for _ in eval_sets]
    for fi,(a,b) in enumerate(GroupKFold(5).split(X,y,groups=meta.ri)):
        pi,ni=pair_indices(meta,y,a,fi)
        diff=X[pi]-X[ni]; paired=vstack([diff,-diff],format='csr')
        model=SGDClassifier(loss='log_loss',alpha=.00015,average=True,max_iter=25,tol=1e-4,random_state=fi+123)
        model.fit(paired,np.r_[np.ones(len(pi)),np.zeros(len(pi))])
        oof[b,0]=model.decision_function(X[b])
        group_n=meta.ri.map(meta.ri.value_counts()).to_numpy()
        # Reweight groups to stop very long dialogues dominating.
        weight=(1/np.sqrt(group_n[a])).astype(np.float32);weight*=np.mean(group_n[a]**.5)
        model2=SGDClassifier(loss='log_loss',alpha=.00015,average=True,max_iter=35,tol=1e-4,random_state=fi+456)
        model2.fit(X[a],y[a],sample_weight=weight)
        oof[b,1]=model2.decision_function(X[b])
        for j,e in enumerate(eval_sets):
            out[j].append(np.column_stack([model.decision_function(e),model2.decision_function(e)]))
        log('pair/weighted fold',fi,len(pi))
        del diff,paired
    return oof,[np.mean(z,axis=0) for z in out]

def chat_scores(df,eval_dfs):
    X=chat_X(df); xe=[chat_X(z) for z in eval_dfs]
    yy=df.target.ne('NONE').to_numpy()
    oof=np.zeros((len(df),2),dtype=np.float32);out=[[] for _ in xe]
    for fi,(a,b) in enumerate(GroupKFold(5).split(X,yy,groups=np.arange(len(df)))):
        pred=[np.zeros((x.shape[0],2),np.float32) for x in xe]
        for k,alpha in enumerate([.00012,.0006]):
            model=SGDClassifier(loss='log_loss',alpha=alpha,average=True,max_iter=40,tol=1e-5,random_state=fi+342)
            model.fit(X[a],yy[a])
            oof[b,k]=model.decision_function(X[b])
            for j,x in enumerate(xe):pred[j][:,k]=model.decision_function(x)
        for j,p in enumerate(pred):out[j].append(p)
        log('chat fold',fi)
    return oof,[np.mean(z,axis=0) for z in out]

def extra_features(meta,D,ls,cs):
    # Original dense features + candidate scores and group-level competition for each model.
    mats=[group_features(meta,D,ls[:,0])] # base model including original 258 numeric features
    for k in range(1,ls.shape[1]):
        g=group_features(meta,np.empty((len(meta),0),np.float32),ls[:,k]);mats.append(g)
    mats.append(cs[meta.ri])
    return np.column_stack(mats).astype(np.float32)

def fit_stack(at,y,avs,depths=((4,15,8),(6,31,8),(None,18,6))):
    out=[[] for _ in avs]
    for depth,leaves,reg in depths:
        model=HistGradientBoostingClassifier(max_iter=230,learning_rate=.05,max_depth=depth,max_leaf_nodes=leaves,l2_regularization=reg,min_samples_leaf=25,early_stopping=False,random_state=11)
        model.fit(at,y)
        for j,av in enumerate(avs):out[j].append(model.decision_function(av))
        log('extended stack',depth,leaves)
    return [np.mean(z,axis=0) for z in out]

def choose_ensemble(v,mv,te,me,oldv,olde,addv,adde):
    # Tune small number of global mixing weights separately per vertical.
    options={}
    for k,av in addv.items():
        for w in [0,.20,.40,.60,.80,1.]:
            name=f'{k}_{w:.1f}'
            z=(1-w)*oldv+w*av;ze=(1-w)*olde+w*adde[k]
            th,metrics=get_thresholds(v,mv,z,False)
            options[name]=(z,ze,th,metrics)
    resv=np.zeros(len(mv));rese=np.zeros(len(me));thresholds={};selected={}
    for vert in v.vertical.unique():
        best=max(q[3][vert] for q in options.values())
        # Prefer smaller new-model weight when a near tie.
        names=sorted(options,key=lambda x:float(x.rsplit('_',1)[-1]))
        n=next(n for n in names if options[n][3][vert]>=best-.001)
        zv,ze,th,metrics=options[n]; vm=v.vertical.to_numpy()[mv.ri]==vert;em=te.vertical.to_numpy()[me.ri]==vert
        resv[vm]=zv[vm];rese[em]=ze[em];thresholds[vert]=th[vert];selected[vert]=n
    print('selected',selected,'thresholds',thresholds,flush=True)
    print('validation',evaluate(v,mv,resv,thresholds,True)[0],flush=True)
    return resv,rese,thresholds,selected

def main():
    tr,v,te=read()
    xt,dt,yt,mt=build(tr,'train');xv,dv,yv,mv=build(v,'val');xe,de,ye,me=build(te,'test')
    oldt,oldv,olde=pickle.load(open('linpred.pkl','rb'))
    qt,qv,qe=pickle.load(open('quickoof.pkl','rb'))
    baseline_e,baseline_v,baseline_th,baseline_sel=pickle.load(open('selected_scores.pkl','rb'))
    if Path('extra_cv.pkl').exists():
        rt,rv,re,ct,cv,ce,stackv,stacke=pickle.load(open('extra_cv.pkl','rb'))
    else:
        rt,(rv,re)=rank_scores(xt,dt,yt,mt,tr,[xv,xe])
        ct,(cv,ce)=chat_scores(tr,[v,te])
        lt=np.column_stack([oldt,qt,rt]);lv=np.column_stack([oldv,qv,rv]);le=np.column_stack([olde,qe,re])
        at=extra_features(mt,dt,lt,ct);av=extra_features(mv,dv,lv,cv);ae=extra_features(me,de,le,ce)
        stackv,stacke=fit_stack(at,yt,[av,ae])
        pickle.dump((rt,rv,re,ct,cv,ce,stackv,stacke),open('extra_cv.pkl','wb'))
    # Independent corrections for dialog existence: use smoothly scaled logits.
    addv={'extended':stackv,'weighted_rank':.6*stackv+.4*rv[:,1], 'chat':stackv+.6*cv[mv.ri,0]}
    adde={'extended':stacke,'weighted_rank':.6*stacke+.4*re[:,1], 'chat':stacke+.6*ce[me.ri,0]}
    resv,rese,th,sel=choose_ensemble(v,mv,te,me,baseline_v,baseline_e,addv,adde)
    pickle.dump((rese,resv,th,sel),open('extra_selected.pkl','wb'))
    preds,_=evaluate(te,me,rese,th)
    out=Path('results');out.mkdir(exist_ok=True)
    pd.DataFrame({'chat_id':te.chat_id,'target_price':preds}).to_csv(out/'answer_v3_model.csv',index=False)
    print('done automatic',flush=True)

if __name__=='__main__':main()
