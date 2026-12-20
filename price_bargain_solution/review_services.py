from audit import *
t=pd.read_csv('upload/test.csv',dtype=str,keep_default_na=False);a=pd.read_csv('results/answer_v1.csv',dtype=str,keep_default_na=False)
me=pickle.load(open('features_test.pkl','rb'))[3]
sc,_,th,_=pickle.load(open('selected_scores.pkl','rb'))
p,c=evaluate(t,me,sc,th)
for i,r in t[(t.vertical=='Services')&(a.target_price=='NONE')].iterrows():
 ms=json.loads(r.payload)
 buyer=[(j,m['text']) for j,m in enumerate(ms) if not m['side']]
 # possibilities not just model candidate
 cand=me[me.ri==i].assign(score=sc[me[me.ri==i].index]).sort_values('score',ascending=False)
 if len(cand)==0:continue
 best=cand.iloc[0]
 if best.score < -7 and not any(re.search(r'\b(?:бюджет|макс\w*|расс?чит\w*|устро\w*|предлож\w*|запла\w*|плачу|договор\w*|улож\w*|деньги|дорог\w*|дешев\w*)\b.{0,35}\d|\d.{0,35}\b(?:бюджет|макс\w*|расс?чит\w*|устро\w*|предлож\w*|запла\w*|плачу|договор\w*|улож\w*|деньги|дорог\w*|дешев\w*)\b',x,re.I) for j,x in buyer):continue
 if best.score<-3.2 and not any(re.search(r'\d+(?:[ ,.]\d+)*\s*(?:₽|руб\w*|тыс\w*|т[. ]?р|к\b|т\b|р\b)|\b\d{3,}\b|\bза\s*\d+|\b(?:бюджет|максимум|предложили|договоримся)\b',x,re.I) for j,x in buyer): continue
 vals=[]
 for z in cand.drop_duplicates('x').head(3).itertuples():
  tx=ms[z.mi]['text']; vals.append(f'{z.x}({z.score:.1f}) {tx[max(0,z.a-65):z.a]}«{tx[z.a:z.b]}»{tx[z.b:z.b+65]}'.replace('\n',' '))
 m=best;prev=ms[m.mi-1]['text'] if m.mi else '';nxt=ms[m.mi+1]['text'] if m.mi+1<len(ms) else ''
 print(i,' | '.join(vals), 'PRE:',prev[-80:].replace('\n',' '),'NEXT:',nxt[:80].replace('\n',' '))
