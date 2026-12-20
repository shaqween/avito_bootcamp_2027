from audit import *
v=pd.read_csv('upload/val.csv',dtype=str,keep_default_na=False); t=pd.read_csv('upload/test.csv',dtype=str,keep_default_na=False)
mv=pickle.load(open('features_val.pkl','rb'))[3]; me=pickle.load(open('features_test.pkl','rb'))[3]
vs,es=pickle.load(open('quick_scores.pkl','rb'))
ql,qe,trees=pickle.load(open('quickstack_scores.pkl','rb'))
qg=np.mean([a[0] for a in trees],0);qge=np.mean([a[1] for a in trees],0)
_,lv,le=pickle.load(open('linpred.pkl','rb'))
try:lv,le,g,ge=pickle.load(open('model_scores.pkl','rb'))
except FileNotFoundError:g=qg;ge=qge
s0=np.mean([a/k for a,k in zip(vs,[3,2,1])],axis=0);s0e=np.mean([a/k for a,k in zip(es,[3,2,1])],axis=0)
# Mix independent models. Each tuple is (validation logits, test logits)
models={
'qg':(qg,qge),'g':(g,ge),'lv':(lv,le),'ql':(ql/2,qe/2),'sgd':(s0,s0e),
'trees':(.7*qg+.3*g,.7*qge+.3*ge),
'mix1':(.6*qg+.15*g+.15*lv+.1*ql/2,.6*qge+.15*ge+.15*le+.1*qe/2),
'mix2':(.4*qg+.25*g+.2*lv+.15*ql/2,.4*qge+.25*ge+.2*le+.15*qe/2),
'mix3':(.35*qg+.15*g+.35*lv+.15*s0,.35*qge+.15*ge+.35*le+.15*s0e),
'mix4':(.25*qg+.15*g+.25*lv+.35*s0,.25*qge+.15*ge+.25*le+.35*s0e)
}
res={}
for name,(a,b) in models.items():
 th,r=get_thresholds(v,mv,a,False); res[name]=(th,r)
 print(name,round(np.mean(list(r.values())),4),{k:round(z,4) for k,z in r.items()},th)
# use per vertical winner or near-best ensemble in order to avoid overfit
sel={}
for cat in v.vertical.unique():
 top=max(r[1][cat] for r in res.values())
 eligible=[name for name in models if res[name][1][cat]>=top-.003]
 pref=['mix1','mix2','mix3','mix4','trees','qg','g','lv','ql','sgd']
 n=next(n for n in pref if n in eligible)
 sel[cat]=n
print('selected', sel)
out=np.zeros(len(me)); ov=np.zeros(len(mv));thr={}
for cat,name in sel.items():
 idx=v.vertical.to_numpy()[mv.ri]==cat; jdx=t.vertical.to_numpy()[me.ri]==cat
 a,b=models[name];ov[idx]=a[idx];out[jdx]=b[jdx]
 thr[cat]=res[name][0][cat]
print('FINAL',evaluate(v,mv,ov,thr,True)[0],thr)
p,c=evaluate(t,me,out,thr)
pd.DataFrame({'chat_id':t.chat_id,'target_price':p}).to_csv('results/answer_model.csv',index=False,encoding='utf-8')
pickle.dump((out,ov,thr,sel),open('selected_scores.pkl','wb'))
