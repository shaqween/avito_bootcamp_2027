"""Refit the v3 ensemble on train+val using the parameters tuned before refit."""
from experiment_v3 import *
from scipy.sparse import vstack
from boundary import lookup,train_counts,proposals,apply

def main():
    tr,va,te=read()
    xt,dt,yt,mt=build(tr,'train');xv,dv,yv,mv=build(va,'val');xe,de,ye,me=build(te,'test')
    data=pd.concat([tr,va],ignore_index=True)
    X=vstack([xt,xv],format='csr');D=np.vstack([dt,dv]);y=np.r_[yt,yv]
    M=pd.concat([mt,mv.assign(ri=mv.ri+len(tr))],ignore_index=True)
    _,_,oldth,oldsel=pickle.load(open('selected_scores.pkl','rb'))
    _,_,th,newsel=pickle.load(open('extra_selected.pkl','rb'))
    if Path('v3_full_raw.pkl').exists():
        lr_e,q_e,rg_e,chat_e,g_e,qg_e,sgd_e,stack_e=pickle.load(open('v3_full_raw.pkl','rb'))
    else:
        lr_oof=np.zeros(len(y)); q_oof=np.zeros(len(y))
        le=[];qe=[]
        for fi,(a,b) in enumerate(GroupKFold(5).split(X,y,groups=M.ri)):
            lr=LogisticRegression(C=1.5,solver='liblinear',max_iter=150,tol=1e-4)
            lr.fit(X[a],y[a]);lr_oof[b]=lr.decision_function(X[b]);le.append(lr.decision_function(xe))
            q=SGDClassifier(loss='log_loss',alpha=.0004,average=True,max_iter=30,tol=1e-4,random_state=fi+70)
            q.fit(X[a],y[a]);q_oof[b]=q.decision_function(X[b]);qe.append(q.decision_function(xe))
            log('full linear fold',fi)
        lr_e=np.mean(le,0);q_e=np.mean(qe,0)
        rg_oof,(rg_e,)=rank_scores(X,D,y,M,data,[xe])
        chat_oof,(chat_e,)=chat_scores(data,[te])
        # Same stack parameters selected originally.
        at=extra_features(M,D,np.column_stack([lr_oof,q_oof,rg_oof]),chat_oof)
        ae=extra_features(me,de,np.column_stack([lr_e,q_e,rg_e]),chat_e)
        stack_e=fit_stack(at,y,[ae])[0]
        def classics(ot,oe,settings,maxit,lr,minleaf):
            a=group_features(M,D,ot);b=group_features(me,de,oe);pred=[]
            for depth,leaves,reg in settings:
                model=HistGradientBoostingClassifier(max_iter=maxit,learning_rate=lr,max_depth=depth,max_leaf_nodes=leaves,l2_regularization=reg,min_samples_leaf=minleaf,early_stopping=False,random_state=11)
                model.fit(a,y);pred.append(model.decision_function(b));log('full classic stack',depth,leaves)
            return np.mean(pred,0)
        g_e=classics(lr_oof,lr_e,[(5,24,3),(7,31,5),(None,15,4)],250,.055,25)
        qg_e=classics(q_oof,q_e,[(4,15,8),(6,31,8),(None,12,6)],180,.055,30)
        sgd=[]
        for alpha,k in zip([.00008,.00025,.0008],[3,2,1]):
            q=SGDClassifier(loss='log_loss',alpha=alpha,average=True,max_iter=35,tol=1e-4,random_state=12)
            q.fit(X,y);sgd.append(q.decision_function(xe)/k)
        sgd_e=np.mean(sgd,0)
        pickle.dump((lr_e,q_e,rg_e,chat_e,g_e,qg_e,sgd_e,stack_e),open('v3_full_raw.pkl','wb'))
    g, qg, lv, ql, s0=g_e,qg_e,lr_e,q_e,sgd_e
    models={'qg':qg,'g':g,'lv':lv,'ql':ql/2,'sgd':s0,'trees':.7*qg+.3*g,
            'mix1':.6*qg+.15*g+.15*lv+.1*ql/2,'mix2':.4*qg+.25*g+.2*lv+.15*ql/2,
            'mix3':.35*qg+.15*g+.35*lv+.15*s0,'mix4':.25*qg+.15*g+.25*lv+.35*s0}
    new={'extended':stack_e,'weighted_rank':.6*stack_e+.4*rg_e[:,1],
         'chat':stack_e+.6*chat_e[me.ri,0]}
    scores=np.zeros(len(me))
    for cat,selection in newsel.items():
        k,w=selection.rsplit('_',1);w=float(w)
        ix=te.vertical.to_numpy()[me.ri]==cat
        scores[ix]=((1-w)*models[oldsel[cat]]+w*new[k])[ix]
    preds,conf=evaluate(te,me,scores,th)
    pd.DataFrame({'chat_id':te.chat_id,'target_price':preds}).to_csv('results/answer_v3_full_model.csv',index=False)
    # The rule bonuses were chosen on the original validation split; do not retune on train+val.
    if Path('rules_selected.pkl').exists():
        from rule_boost import cues
        _,_,_,rule_params=pickle.load(open('rules_selected.pkl','rb'))
        features=cues(te,me)
        for cat,(weight,mask) in rule_params.items():
            ix=te.vertical.to_numpy()[me.ri]==cat
            scores[ix]+=weight*np.max(features*mask,axis=1)[ix]
        preds,conf=evaluate(te,me,scores,th)
    if Path('boundary_result.pkl').exists():
        params,_,_=pickle.load(open('boundary_result.pkl','rb'))
        dtables=lookup(M);de=lookup(me);counts=train_counts(data,M,dtables)
        pro=proposals(te,me,scores,de,counts,preds)
        for cat,args in params.items():
            ix=te.vertical==cat;newpred=apply(preds,pro,*args);preds[ix]=newpred[ix]
    pd.DataFrame({'chat_id':te.chat_id,'target_price':preds}).to_csv('results/answer_v3_full.csv',index=False)
    pickle.dump((scores,th,newsel),open('v3_full_selected.pkl','wb'))
    log('full result',pd.Series(preds).ne('NONE').sum())
if __name__=='__main__':main()
