import os
os.environ['OMP_NUM_THREADS']='4'
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
import re,sys,json,time,math,collections,pickle
import numpy as np,pandas as pd
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction import FeatureHasher
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.ensemble import HistGradientBoostingClassifier,ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from candidate import gen,PLACE,isnum,isunit
from evalf import macro_f1
START=time.time()
def log(*x):print(round(time.time()-START,1),*x,flush=True)
def clean(t):
    t=PLACE.sub(' PLACE ',t.lower().replace('ё','е'))
    return re.sub(r'\s+',' ',t).strip()
def norm(t):
    t=clean(t)
    return re.sub(r'\d+(?:[,.]\d+)*',' # ',t)
def words(t):return re.findall(r'[а-яa-zё]+|#+|[!?%₽$€+\-.,/]',t.lower())
def num(t):
    x=t.lower().replace('ё','е')
    z=re.findall(r'\d+',x)
    if not z:
        if re.search(r'мил[ьли]*он|лям|лимон',x):return 1e6
        if 'сотк' in x or 'сотен' in x:return 100
        if 'тыс' in x or 'тыщ' in x:return 1000
        if 'полтин' in x:return 50
        if 'пятер' in x:return 5
        if 'десятк' in x:return 10
        for a,b in [('одн',1),('два',2),('две',2),('три',3),('четыр',4),('пять',5),('шесть',6),('семь',7),('восемь',8),('девять',9),('сто',100)]:
            if x.startswith(a):return b
        return 1
    if re.search(r'\d\s*[–—-]\s*\d',x):
        a=float(z[-1])
    elif len(z)>1 and all(len(k)==3 for k in z[1:]):
        a=float(''.join(z))
    else:
        m=re.match(r'[^\d]*(\d+[.,]\d+)',x)
        a=float(m.group(1).replace(',','.')) if m else float(z[0])
    if re.search(r'млн|мил|миль|лям|лимон|\d\s*м(?:л)?\b',x):a*=1e6
    elif re.search(r'тыс|тыщ|\d\s*(?:тр|т|к|k|кк|тыр)\b',x):a*=1000
    return a
def adjust(n,t,v):
    # For comparison only. Colloquial abbreviated figures are common.
    if re.search(r'₽|руб|\d\s*р\b|млн|мил|тыс|тыщ|\d\s*(?:к|k|т|тр|м|мл|млн)\b',t.lower()):return n
    if v=='Transport':
        if n<10:return n*1e6
        if n<10000:return n*1000
    if v=='Realty':
        if n<15:return n*1e6
        if n<10000:return n*1000
    if v=='Goods' and n<20:return n*1000
    return n
PAT = [
r'\bза\s*$',r'\bдо\s*$',r'\bпо\s*$',r'\bот\s*$',r'\b(?:максимум|макс|край|потолок|лимит|бюджет)\w*\b',r'\b(?:предлож|готов|куп|забер|возьм|беру|приобрет|отдад|отдайте|продад|уступ|договор|рассмотр|опла|дам|дать|брать|плат|соглас|устро|сойдем)\w*',r'\b(?:деньги|налич|налом|нал|на руках|есть|могу|можем|сможем|можно|реальн)\w*',r'\b(?:сколько|цена|цену|стоим|торг|скид|скин|сброс|сниз|дешев|дорог)\w*',r'\b(?:нет|не|ни|никогда|дорого|дороговато|дороже|мало|отказ|неинтерес)\w*',r'\b(?:достав|пересыл|почт|авито|сдэк|комисс)\w*',r'\b(?:допла|обмен|разниц|взамен|бартер)\w*',r'\b(?:скид|скин|сброс|сниз|вычет|уступк|накин|накинуть)\w*',r'\b(?:год|лет|час|минут|месяц|суток|сутки|дней|дня|числа|сентябр|август|июл|июн|апрел|мая|март|феврал|январ|ноябр|декабр|октябр)\w*',r'\b(?:штук|колич|размер|км|пробег|метр|м2|м²|лош|кг|литр|ватт|гб|gb|iphone|айфон|этаж|комнат|человек|детей)\w*',r'\b(?:ремонт|вложен|запчаст|кредит|ипотек|рассроч|аванс|задат|предоплат|взнос|залог)\w*',r'\b(?:рынок|стоил|стоят|стоит|видел|нашел|нашла|покупал|покупала|продавал|продают|новый|магазин|другие)\w*',r'\b(?:только|больше|выше|меньше|ниже|не более|не хватает|не потян|в пределах|в районе|около|примерно|ориентир|рассчитыва)\w*',r'\b(?:привет|здравствуйте|добрый|доброе|доброго|день|вечер|утро)\w*',r'\b(?:спасибо|хорошо|ладно|подходит|подойдет|соглас|приезжайте|забирайте|подума|нет|не могу|не подходит|мало)\w*',r'\b(?:от|до|или|либо|плюс|минус|вместе|все|всего)\b']
PATS=[re.compile(p,re.I) for p in PAT]
def flags(t):return [int(re.search(p,t)!=None) for p in PATS]
def make_rows(df):
    allrows=[]
    for ri,r in enumerate(df.itertuples()):
        ms=json.loads(r.payload)
        ts=[m.get('text') or '' for m in ms]
        ss=[bool(m['side']) for m in ms]
        if not ts:continue
        norms=[norm(t) for t in ts]
        msgcs=[gen(t) for t in ts]
        full=[]
        for mi,t in enumerate(ts):
            if ss[mi]:continue
            for a,b in msgcs[mi]:
                x=t[a:b]; val=num(x); adj=adjust(val,x,r.vertical)
                full.append((mi,a,b,x,val,adj))
        if not full:continue
        # seller numbers for comparison; maximal token spans only
        sellers=[]
        for mi,t in enumerate(ts):
            if not ss[mi]:continue
            c=msgcs[mi]
            for a,b in c:
                if any(e>b and s==a for s,e in c):continue
                x=t[a:b]; sellers.append((mi,adjust(num(x),x,r.vertical)))
        for mi,a,b,x,n,adj in full:
            t=ts[mi]; l=t[:a]; rr=t[b:]; v=r.vertical
            pre=clean(l); post=clean(rr); cl=norm(l); cr=norm(rr)
            xx=clean(x); sx=re.sub(r'\d','0',xx); sx2=re.sub(r'0+','0',sx)
            # context from nearest earlier and later messages (role distinguished)
            pmi=mi-1 if mi else None; nmi=mi+1 if mi+1<len(ts) else None
            ps=next((j for j in range(mi-1,-1,-1) if ss[j]),None)
            ns=next((j for j in range(mi+1,len(ts)) if ss[j]),None)
            pb=next((j for j in range(mi-1,-1,-1) if not ss[j]),None)
            nb=next((j for j in range(mi+1,len(ts)) if not ss[j]),None)
            earlier=norms[ps] if ps is not None else ''; later=norms[ns] if ns is not None else ''
            before=norms[pmi] if pmi is not None else ''; after=norms[nmi] if nmi is not None else ''
            masked=cl[-170:]+' <PRICE> '+cr[:170]
            f={}
            def add(k,w=1.):f[k]=w
            def categorical(k,z):add(k+'='+str(z));add(v+':'+k+'='+str(z),.65)
            def ng(k,s,limit=70,ngrams=(1,2),weight=1.):
                ws=words(s)[:limit]
                for n_ in ngrams:
                    for j in range(len(ws)-n_+1):
                        add(k+':'+'_'.join(ws[j:j+n_]),weight)
            def charng(k,s,minn=3,maxn=5,weight=.65):
                s=re.sub(r'\s+',' ',s)
                for n_ in range(minn,maxn+1):
                    for j in range(len(s)-n_+1):
                        add(k+':'+s[j:j+n_],weight)
            categorical('vertical',v);categorical('shape',sx);categorical('shapeshort',sx2)
            categorical('text',xx);categorical('len',len(x));categorical('nwords',len(x.split()))
            categorical('numlen',len(re.sub(r'\D','',x)));categorical('num_round',round(math.log10(n+1),1))
            categorical('msg_role_prev',ss[pmi] if pmi is not None else 'none')
            categorical('msg_role_next',ss[nmi] if nmi is not None else 'none')
            # context boundaries exact/normalised
            for k in range(1,17):
                if len(cl)>=k:add('LS'+str(k)+':'+cl[-k:],.8)
                if len(cr)>=k:add('RS'+str(k)+':'+cr[:k],.8)
            lw=words(cl); rw=words(cr)
            for k in range(1,5):
                categorical('lw'+str(k),' '.join(lw[-k:]) if len(lw)>=k else 'BOS')
                categorical('rw'+str(k),' '.join(rw[:k]) if len(rw)>=k else 'EOS')
            categorical('puncL',l[-1:] or 'BOS');categorical('puncR',rr[:1] or 'EOS')
            categorical('near', ' '.join(lw[-2:])+' * '+' '.join(rw[:2]))
            for k in range(1,6):
                if len(lw)>=k:categorical('posL'+str(k),lw[-k])
                if len(rw)>=k:categorical('posR'+str(k),rw[k-1])
            ng('local',masked)
            ng('l',cl[-110:]);ng('r',cr[:110]);ng('prev',earlier[-200:]);ng('next',later[:200:])
            ng('prevB',norms[pb][-120:] if pb is not None else '',40)
            ng('nextB',norms[nb][:120] if nb is not None else '',40)
            charng('left',cl[-53:]);charng('right',cr[:53]);charng('span',sx[:30],1,4,1.)
            charng('prev',earlier[-60:],3,4,.45);charng('next',later[:60],3,4,.45)
            # combined interactions
            for z in lw[-3:]:add('leftshape:'+z+':'+sx2)
            for z in rw[:3]:add('rightshape:'+z+':'+sx2)
            # numerical features
            d=[]
            def ap(*z):d.extend(z)
            def ln(q):return math.log1p(max(q,0))
            def rat(a,b):return math.log10((max(a,0)+1)/(max(b,0)+1))
            ap(['Goods','Transport','Realty','Services'].index(v),mi,len(ts),mi/len(ts),len(t),len(l),len(rr),a/(len(t)+1),b/(len(t)+1),len(x),len(xx),len(x.split()),len(re.findall(r'\d+',x)),len(re.sub(r'\D','',x)),ln(n),ln(adj),int(n%10==0),int(n%100==0),int(n%1000==0),int(x.isdigit()),int(any(c.isdigit() for c in x)),int(any(c.isalpha() for c in x)),int(' ' in x),int(',' in x),int('.' in x),int('₽' in x),int(re.search(r'тыс|тыщ|\d\s*[тк]\b|млн|мил|руб|\d\s*р\b|₽',xx)!=None),int(re.search(r'\d\s*[-–—]\s*\d',x)!=None),int(bool(re.search(r'\d+\s+\d+',x))),int(l[-1:].isdigit()),int(l[-1:].isalpha()),int(rr[:1].isdigit()),int(rr[:1].isalpha()),int(bool(re.match(r'^\s*\d',rr))),int(bool(re.search(r'\d\s*$',l))),int(not pre),int(not post),int(not words(cl)),int(not words(cr)),int(len(words(masked))<4),int(bool(re.match(r'^\s*[?!.]',rr))),int(bool(re.match(r'^\s*[%°]',rr))),int(bool(re.match(r'^\s*(?:₽|руб|тыс|тыщ|млн|мил|р\b|т\b|к\b|тр\b)',rr.lower()))),int(bool(re.search(r'\d[.,]$',l))),int(bool(re.match(r'[.,]\d',rr))))
            same=[(ma,mb,ma_,mb_,mv,madj) for ma,mb,ma_,mb_,mv,madj in []] # unused
            sc=[c for c in full if c[0]==mi]
            ap(len(full),len(sc),sum(c[1]==a for c in sc),sum(c[2]==b for c in sc),sum(c[1]==a and c[2]>b for c in sc),sum(c[2]==b and c[1]<a for c in sc),sum(c[1]<a and c[2]>=b for c in sc),sum(c[1]<=a and c[2]>b for c in sc),sum(c[2]<=a for c in sc),sum(c[1]>=b for c in sc),sum(c[0]<mi for c in full),sum(c[0]>mi for c in full),sum(c[3]==x for c in full),sum(c[5]>adj for c in sc),sum(c[5]>adj for c in full),sum(c[5]<adj for c in full),rat(adj,max(c[5] for c in full)),rat(adj,max(c[5] for c in sc)),sum(not k for k in ss),sum(ss))
            for sell in [sellers,[c for c in sellers if c[0]<mi],[c for c in sellers if c[0]>mi],[c for c in sellers if c[0]==ps],[c for c in sellers if c[0]==ns]]:
                if sell:
                    q=[rat(adj,c[1]) for c in sell]; near=min(q,key=abs)
                    ap(len(sell),near,min(q),max(q),sum(abs(r)<0.01 for r in q),sum(r<0 for r in q),sum(r>0 for r in q))
                else:ap(0,0,0,0,0,0,0)
            for z in [cl[-60:],cr[:60],cl[-180:]+cr[:180],earlier[-180:],later[:180],before[-140:],after[:140]]:
                ap(*flags(z))
            for k in [pmi,nmi,ps,ns,pb,nb]:ap(-1 if k is None else abs(k-mi),0 if k is None else len(ts[k]),0 if k is None else len(msgcs[k]))
            # discretize numerical info for linear classifier, approximate interactions with vertical
            arr=np.array(d,dtype=np.float32)
            for j,value in enumerate(d):
                if abs(value)<=10: binned=round(value,1)
                else:binned=round(math.copysign(math.log1p(abs(value)),value),1)
                add('d'+str(j)+'='+str(binned),.65)
                if j<90:add(v+'d'+str(j)+'='+str(binned),.5)
            # pattern interactions, purpose cues near numbers
            for j,val in enumerate(flags(cl[-60:])+flags(cr[:60])):
                if val:add('flagx'+str(j)+'='+sx2,.8)
            allrows.append((ri,mi,a,b,x, int(getattr(r,'target','NONE')==x),arr,f))
    return allrows

def build(df,name):
    path='features_'+name+'.pkl'
    if os.path.exists(path):return pickle.load(open(path,'rb'))
    rows=make_rows(df)
    log(name,'rows',len(rows))
    X=FeatureHasher(n_features=2**19,input_type='dict',dtype=np.float32,alternate_sign=False).transform((r[7] for r in rows))
    D=np.stack([r[6] for r in rows]); y=np.array([r[5] for r in rows],dtype=np.int8); meta=pd.DataFrame([r[:5] for r in rows],columns=['ri','mi','a','b','x'])
    data=X,D,y,meta
    pickle.dump(data,open(path,'wb'),protocol=5)
    log(name,X.shape,X.nnz,D.shape)
    return data

def group_features(meta,D,p):
    arr=np.zeros((len(p),14),dtype='float32')
    for _,g in meta.groupby('ri',sort=False):
        idx=g.index.to_numpy(); vals=p[idx]
        order=np.argsort(vals)[::-1]
        for j,i in enumerate(idx):
            cand=g.iloc[j]
            others=np.arange(len(g))!=j
            d=vals[others]; best=vals[order[0]]
            same=(g.mi.to_numpy()==cand.mi)
            overlap=same & (g.a.to_numpy()<cand.b) & (g.b.to_numpy()>cand.a)
            otherdistinct=~overlap
            rival=vals[otherdistinct]
            occ=(g.x.to_numpy()==cand.x)
            arr[i]=[best, vals[j]-best, np.sum(vals>vals[j]), float(d.max()) if len(d) else -20, vals[j]-(float(d.max()) if len(d) else -20),float(rival.max()) if len(rival) else -20,vals[j]-(float(rival.max()) if len(rival) else -20),len(idx),np.sum(vals>0),np.sum(vals>-2),np.sum(occ),np.sum(overlap),np.max(vals[occ]),np.mean(vals)]
    return np.column_stack([p,D,arr])

def evaluate(df,meta,scores,threshold=0.,verbose=False):
    m=meta.copy();m['score']=scores
    # choose highest-scoring exact text candidate
    ix=m.groupby('ri').score.idxmax()
    best=m.loc[ix].set_index('ri')
    pred=np.full(len(df),'NONE',dtype=object); conf=np.full(len(df),-999,dtype=float)
    v=df.vertical.to_numpy()
    for i,r in best.iterrows():
        t=threshold.get(v[i],0) if isinstance(threshold,dict) else threshold
        conf[i]=r.score
        if r.score>t:pred[i]=r.x
    if 'target' in df:
        return macro_f1(dict(zip(df.chat_id,pred)),df,verbose),pred,conf
    return pred,conf

def tune(df,meta,scores):
    best={}; base=evaluate(df,meta,scores,0,True)[0]
    log('at 0',base)
    for v in df.vertical.unique():
        opts=[]
        for t in np.arange(-3.5,2.01,.15):
            a,_,_=evaluate_fast(df,meta,scores,t,True)
            opts.append((a[1][v],t))
        best[v]=max(opts)[1]
    a,p,c=evaluate(df,meta,scores,best,True)
    log('tuned',a,best)
    return best,a
def evaluate_fast(df,meta,scores,threshold,verbose):
    global ecache
    key=id(scores)
    if key not in ecache:
        m=meta.copy();m['score']=scores
        ix=m.groupby('ri').score.idxmax(); best=m.loc[ix]; 
        x=np.full(len(df),'NONE',dtype=object); conf=np.full(len(df),-999.,dtype=float)
        x[best.ri]=best.x;conf[best.ri]=best.score
        ecache[key]=x,conf
    x,c=ecache[key]
    pr=np.where(c>threshold,x,'NONE')
    return macro_f1(dict(zip(df.chat_id,pr)),df,verbose),pr,c
ecache={}
if __name__=='__main__':
    tr,va,te=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]
    xt,dt,yt,mt=build(tr,'train');xv,dv,yv,mv=build(va,'val');xe,de,ye,me=build(te,'test')
    # cross-fit linear models for second-stage ranker
    fitpath='linpred.pkl'
    if os.path.exists(fitpath):oof,lv,le=pickle.load(open(fitpath,'rb'))
    else:
        oof=np.zeros(len(yt)); vv=[];ee=[]
        for fi,(a,b) in enumerate(GroupKFold(5).split(xt,yt,groups=mt.ri)):
            lr=LogisticRegression(C=1.5,solver='liblinear',max_iter=150,tol=1e-4)
            lr.fit(xt[a],yt[a]);oof[b]=lr.decision_function(xt[b]);vv.append(lr.decision_function(xv));ee.append(lr.decision_function(xe))
            log('linear fold',fi,evaluate(va,mv,vv[-1],0,True)[0])
        lv=np.mean(vv,0);le=np.mean(ee,0)
        pickle.dump((oof,lv,le),open(fitpath,'wb'))
    log('linear ensemble',evaluate(va,mv,lv,0,True)[0]);tune(va,mv,lv)
    at=group_features(mt,dt,oof);av=group_features(mv,dv,lv);ae=group_features(me,de,le)
    log('stack inputs',at.shape)
    preds=[]
    for depth,leaves,reg in [(5,24,3),(7,31,5),(None,15,4)]:
        gb=HistGradientBoostingClassifier(max_iter=250,learning_rate=.055,max_depth=depth,max_leaf_nodes=leaves,l2_regularization=reg,min_samples_leaf=25,early_stopping=False,random_state=11)
        gb.fit(at,yt)
        gv=gb.decision_function(av);ge=gb.decision_function(ae)
        preds.append((gv,ge))
        log('tree',depth,evaluate(va,mv,gv,0,True)[0])
    gv=np.mean([p[0] for p in preds],0);ge=np.mean([p[1] for p in preds],0)
    for alpha in [0,.25,.5,.75,1]:
        blend=alpha*lv+(1-alpha)*gv
        log('blend',alpha)
        tune(va,mv,blend)
    pickle.dump((lv,le,gv,ge),open('model_scores.pkl','wb'))
