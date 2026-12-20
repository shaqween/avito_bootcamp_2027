"""High-precision offer cues: tune conservative score bonuses on val, not test."""
from solve import *
from audit import get_thresholds
from itertools import product
from pathlib import Path
from boundary import MONEY

# The left/right boundaries refer to the literal candidate, not normalized labels.
OFFER=r'(?:забер\w*|возьм\w*|беру\b|купл\w*|купить|приобрет\w*|отдад\w*|отдать|продад\w*|сдад\w*|уступ\w*|договор\w*|смож\w*|сдела\w*|рассмотр\w*|запла\w*|оплач\w*|устро\w*|поед\w*|прие\w*|подъед\w*)'
BUDGET=r'(?:бюджет|потолок|максимум|макс\b|предел|лимит|край\b|рассчитыва\w*|расчитыва\w*|ориентир\w*)'
PREVQ=r'(?:како\w*\s+(?:у вас\s+)?(?:бюджет|цен\w*|сумм\w*)|(?:ваш\w*\s+(?:цен\w*|бюджет|сумм\w*))|сколько\s+(?:у вас|готов\w*|хотел\w*|предлага\w*|дадите|мож\w*)|(?:на какую|на сколько|в какую)\s+(?:сумм\w*|цен\w*|бюджет)|по цене\s+что|какая\s+.*крайняя\s+цен)'
NEG=r'(?:не\s+(?:готов\w*|буду|купл\w*|по\s+карману|могу\s+(?:дать|платить|купить|забрать))|дороговато|слишком дорого|неинтересно|дорого|не\s+интересно)'
NONPRICE=r'(?:доставк\w*|пересыл\w*|доплат\w*|скидк\w*|задат\w*|предоплат\w*|залог\w*|перв\w*\s+взнос|скин\w*\s+(?:на|до)|пробег|км\b|квадрат\w*|час\w*|года|лет\b|гб\b|номер\b|штук\b)'
def cues(df,meta):
    out=np.zeros((len(meta),6),np.float32); cache={}
    for i,g in meta.groupby('ri',sort=False):
        ms=json.loads(df.payload.iloc[i])
        for r in g.itertuples():
            txt=ms[r.mi].get('text') or ''; l=txt[:r.a].lower().replace('ё','е');rr=txt[r.b:].lower().replace('ё','е')
            lo,ro=l[-65:],rr[:65]; a=l[-25:];b=rr[:30]
            # Prevent selecting incomplete decimal/scale expressions.
            if not (MONEY.fullmatch(r.x) and re.search(r'\d',r.x)):continue
            if re.match(r'^[\d]|^[.,]\d',rr) or re.search(r'\d[.,]$',l):continue
            # candidate starts or ends inside an alphanumeric technical token.
            if rr[:1].isdigit() or l[-1:].isdigit():continue
            # don't select obviously partial prefix with an immediately following scale.
            if re.match(r'^\s*(?:тыс\w*|млн|руб\w*|₽|к\b|тр\b|т\b|р\b)',rr,re.I):continue
            prev=next((m.get('text') or '' for m in reversed(ms[:r.mi]) if m['side']), '').lower()
            nxt=next((m.get('text') or '' for m in ms[r.mi+1:] if m['side']), '').lower()
            bad=bool(re.search(NEG,lo+ro)) or bool(re.search(NONPRICE,a+b))
            # Distinguish refusal in seller's response (valid offer) from buyer refusal.
            if bad:continue
            nearleft=bool(re.search(r'\b(?:за|до|на|по)\s*$',l))
            budget=bool(re.search(BUDGET+r'\W*(?:у меня|наш|мой|примерно|условно|до|в районе|в пределах)?\W*$',lo))
            budget_right=bool(re.match(r'^\s*(?:это\s+)?'+BUDGET+r'\b',rr))
            direct=(nearleft and bool(re.match(r'^\s*[,.:;!?-]*\s*(?:сегодня\s+|завтра\s+|сразу\s+|где-то\s+|примерно\s+|наличными\s+|пожалуйста\s+|можно\s+|вы\s+|реально\s+|могу\s+|бы\s+)*'+OFFER,ro)))
            offerleft=bool(re.search(r'(?:готов\w*|могу|можем|смогу|предлага\w*|предлож\w*|купл\w*|забер\w*|возьм\w*|дам|запла\w*)\s+(?:[а-яё]+\s+){0,4}(?:за|до|на)?\s*$',lo))
            if direct:out[r.Index,0]=1
            if offerleft and (nearleft or re.search(r'\b(?:предлагаю|предложить|дам|бюджет)\b',lo)):out[r.Index,1]=1
            if budget or budget_right:out[r.Index,2]=1
            if not l.strip() and not rr.strip(' ?!.\n\t') and re.search(PREVQ,prev[-150:]):out[r.Index,3]=1
            if nearleft and re.search(r'\b(?:нет|не\s+могу|мало|не\s+интересно|не\s+отдам|дорого|не\s+устраивает|не\s+готов|без торга)\b',nxt[:140]) and re.search(OFFER,lo+ro):out[r.Index,4]=1
            if re.match(r'^\s*[,;!?-]*\s*(?:не больше|больше не|край|потолок|могу|дам|даю|цену предлагаю)\b',rr):out[r.Index,5]=1
    return out

def main():
    tr,va,te=[pd.read_csv('upload/'+n+'.csv',dtype=str,keep_default_na=False) for n in ['train','val','test']]
    mt,mv,me=[pickle.load(open('features_'+n+'.pkl','rb'))[3] for n in ['train','val','test']]
    if Path('rules_features.pkl').exists():ft,fv,fe=pickle.load(open('rules_features.pkl','rb'))
    else:
        ft,fv,fe=[cues(df,m) for df,m in zip([tr,va,te],[mt,mv,me])]
        pickle.dump((ft,fv,fe),open('rules_features.pkl','wb'))
    yt=(mt.x==tr.target.to_numpy()[mt.ri]).to_numpy()
    # Use train precision as reliability weights, then choose scale on validation.
    print('train rules precision')
    for j in range(ft.shape[1]):
        print(j,int(ft[:,j].sum()),float(yt[ft[:,j]>0].mean()) if ft[:,j].sum() else 0.)
    se,sv,th,sel=pickle.load(open('extra_selected.pkl','rb'))
    baseline= evaluate(va,mv,sv,th,True)[0]
    print('baseline',baseline)
    # conservative candidates; favor precise direct offer patterns over general budget words.
    options=[]
    for w,mask in product([.35,.7,1.05,1.4,2.],[np.array([1,1,1,1,1,1]),np.array([1,1,0,0,1,0]),np.array([1,1,1,0,1,1]),np.array([0,0,1,0,0,0])]):
        a=sv+w*np.max(fv*mask,axis=1);b=se+w*np.max(fe*mask,axis=1)
        # Hold threshold fixed: rule is for false negatives, not a free threshold tune.
        val=evaluate(va,mv,a,th,True)[0]
        options.append((w,mask,a,b,val))
    zv=sv.copy();ze=se.copy();params={}
    for v in va.vertical.unique():
        best=baseline[1][v]
        for w,mask,a,b,val in options:
            if val[1][v]>best+1e-9:
                best=val[1][v];params[v]=(w,mask)
        if v in params:
            w,mask=params[v];ix=va.vertical.to_numpy()[mv.ri]==v;ie=te.vertical.to_numpy()[me.ri]==v
            zv[ix]=(sv+w*np.max(fv*mask,axis=1))[ix];ze[ie]=(se+w*np.max(fe*mask,axis=1))[ie]
    print('rule result',evaluate(va,mv,zv,th,True)[0],params)
    pickle.dump((ze,zv,th,params),open('rules_selected.pkl','wb'))
    pred,_=evaluate(te,me,ze,th)
    pd.DataFrame({'chat_id':te.chat_id,'target_price':pred}).to_csv('results/answer_v3_rules.csv',index=False)

if __name__=='__main__':main()
