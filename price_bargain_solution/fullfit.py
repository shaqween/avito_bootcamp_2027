from solve import *
from audit import *
from sklearn.linear_model import SGDClassifier
from scipy.sparse import vstack
tr,va,te=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]
xt,dt,yt,mt=build(tr,'train');xv,dv,yv,mv=build(va,'val');xe,de,ye,me=build(te,'test')
X=vstack([xt,xv]).tocsr();D=np.vstack([dt,dv]);y=np.concatenate([yt,yv]);m=pd.concat([mt,mv.assign(ri=mv.ri+len(tr))],ignore_index=True)
vert=np.concatenate([tr.vertical.to_numpy(),va.vertical.to_numpy()])[m.ri]
evert=te.vertical.to_numpy()[me.ri]
oof=np.zeros(len(y));ev=[];sv=[];special=np.zeros(len(y))
for fi,(a,b) in enumerate(GroupKFold(5).split(X,y,groups=m.ri)):
 model=SGDClassifier(loss='log_loss',alpha=.00035,average=True,max_iter=35,tol=1e-4,random_state=fi+100)
 model.fit(X[a],y[a]);oof[b]=model.decision_function(X[b]);ev.append(model.decision_function(xe))
 s=np.zeros(len(me))
 for v in np.unique(vert):
  ai=a[vert[a]==v];bi=b[vert[b]==v]; ei=np.where(evert==v)[0]
  model=SGDClassifier(loss='log_loss',alpha=.0006,average=True,max_iter=40,tol=1e-4,random_state=fi+9)
  model.fit(X[ai],y[ai]);special[bi]=model.decision_function(X[bi]);s[ei]=model.decision_function(xe[ei])
 sv.append(s)
 log('full fold',fi)
ev=np.mean(ev,0);sv=np.mean(sv,0)
a=group_features(m,D,oof);b=group_features(me,de,ev)
a=np.column_stack([a,special]);b=np.column_stack([b,sv])
out=[]
for depth,leaves,reg in [(4,15,8),(6,31,8),(None,12,6)]:
 gb=HistGradientBoostingClassifier(max_iter=200,learning_rate=.055,max_depth=depth,max_leaf_nodes=leaves,l2_regularization=reg,min_samples_leaf=25,early_stopping=False,random_state=11)
 gb.fit(a,y);out.append(gb.decision_function(b));log('full tree',depth)
 pickle.dump((ev,sv,out),open('full_scores.pkl','wb'))
