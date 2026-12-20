"""Train vertical-specific candidates to compare with pooled models."""
from experiment_v3 import *
from pathlib import Path
def main():
    tr,v,te=read();xt,dt,yt,mt=build(tr,'train');xv,dv,yv,mv=build(v,'val');xe,de,ye,me=build(te,'test')
    vt=tr.vertical.to_numpy()[mt.ri];vv=v.vertical.to_numpy()[mv.ri];ve=te.vertical.to_numpy()[me.ri]
    if Path('special_scores.pkl').exists():st,sv,se,gv,ge=pickle.load(open('special_scores.pkl','rb'))
    else:
        st=np.zeros(len(mt));svs=[];ses=[]
        for fi,(a,b) in enumerate(GroupKFold(5).split(xt,yt,groups=mt.ri)):
            sv=np.zeros(len(mv));se=np.zeros(len(me))
            for cat in np.unique(vt):
                ia=a[vt[a]==cat];ib=b[vt[b]==cat];iv=np.where(vv==cat)[0];ie=np.where(ve==cat)[0]
                model=SGDClassifier(loss='log_loss',alpha=.0006,average=True,max_iter=40,tol=1e-4,random_state=fi+9)
                model.fit(xt[ia],yt[ia]);st[ib]=model.decision_function(xt[ib]);sv[iv]=model.decision_function(xv[iv]);se[ie]=model.decision_function(xe[ie])
            svs.append(sv);ses.append(se);log('specific fold',fi)
        sv=np.mean(svs,0);se=np.mean(ses,0)
        lt,lv,le=pickle.load(open('linpred.pkl','rb'));qt,qv,qe=pickle.load(open('quickoof.pkl','rb'))
        rt,rv,re,ct,cv,ce,stackv,stacke=pickle.load(open('extra_cv.pkl','rb'))
        at=extra_features(mt,dt,np.column_stack([lt,qt,rt,st]),ct)
        av=extra_features(mv,dv,np.column_stack([lv,qv,rv,sv]),cv)
        ae=extra_features(me,de,np.column_stack([le,qe,re,se]),ce)
        gv,ge=fit_stack(at,yt,[av,ae])
        pickle.dump((st,sv,se,gv,ge),open('special_scores.pkl','wb'))
    pth='prior_selected.pkl' if Path('prior_selected.pkl').exists() else 'rules_selected.pkl'
    basee,basev,th0,_=pickle.load(open(pth,'rb'))
    # Recalibrate each vertical rather than applying raw scores.
    z,w,th,sel=choose_ensemble(v,mv,te,me,basev,basee,{'vertical_stack':gv,'vertical_sgd':sv},{'vertical_stack':ge,'vertical_sgd':se})
    pickle.dump((w,z,th,sel),open('special_selected.pkl','wb'))
    p,_=evaluate(te,me,w,th);_,pv,_=evaluate(v,mv,z,th,True)
    pd.DataFrame({'chat_id':te.chat_id,'target_price':p}).to_csv('results/answer_v3_special.csv',index=False)
    pd.DataFrame({'chat_id':v.chat_id,'target_price':pv}).to_csv('results/val_predictions_v3_special.csv',index=False)
if __name__=='__main__':main()
