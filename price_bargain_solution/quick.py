from solve import *
from sklearn.linear_model import SGDClassifier
tr,va,te=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]
xt,dt,yt,mt=build(tr,'train');xv,dv,yv,mv=build(va,'val');xe,de,ye,me=build(te,'test')
vv=[];ee=[]
for alpha in [0.00008,0.00025,0.0008]:
  model=SGDClassifier(loss='log_loss',alpha=alpha,average=True,max_iter=35,tol=1e-4,random_state=12)
  model.fit(xt,yt)
  v=model.decision_function(xv);e=model.decision_function(xe)
  log('sgd',alpha,evaluate(va,mv,v,0,True)[0])
  vv.append(v);ee.append(e)
  pickle.dump((vv,ee),open('quick_scores.pkl','wb'))
