from solve import *
from audit import get_thresholds
from sklearn.linear_model import SGDClassifier
tr,va,te=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]
xt,dt,yt,mt=build(tr,'train');xv,dv,yv,mv=build(va,'val');xe,de,ye,me=build(te,'test')
if os.path.exists('quickoof.pkl'):
 oof,vv,ee=pickle.load(open('quickoof.pkl','rb'))
else:
 oof=np.zeros(len(yt));vv=[];ee=[]
 for fi,(a,b) in enumerate(GroupKFold(5).split(xt,yt,groups=mt.ri)):
  model=SGDClassifier(loss='log_loss',alpha=.0004,average=True,max_iter=30,tol=1e-4,random_state=fi+70)
  model.fit(xt[a],yt[a]);oof[b]=model.decision_function(xt[b]);vv.append(model.decision_function(xv));ee.append(model.decision_function(xe))
  log('fold',fi,evaluate(va,mv,vv[-1],0,True)[0])
 vv=np.mean(vv,0);ee=np.mean(ee,0)
 pickle.dump((oof,vv,ee),open('quickoof.pkl','wb'))
log('quick5 ensemble');get_thresholds(va,mv,vv)
at=group_features(mt,dt,oof);av=group_features(mv,dv,vv);ae=group_features(me,de,ee)
log('stack',at.shape)
preds=[]
for depth,leaves,reg in [(4,15,8),(6,31,8),(None,12,6)]:
 gb=HistGradientBoostingClassifier(max_iter=180,learning_rate=.055,max_depth=depth,max_leaf_nodes=leaves,l2_regularization=reg,min_samples_leaf=30,early_stopping=False,random_state=11)
 gb.fit(at,yt)
 gv=gb.decision_function(av);ge=gb.decision_function(ae)
 preds.append((gv,ge))
 log('tree',depth);get_thresholds(va,mv,gv)
 pickle.dump((vv,ee,preds),open('quickstack_scores.pkl','wb'))
