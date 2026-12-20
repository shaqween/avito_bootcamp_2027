from diffreview import *
pat=re.compile(r'(?:(?:\b(?:бюджет|максимум|макс|потолок|лимит|предел|рассчитыва\w*|расчитыва\w*|рассчитыва\w*|предлага\w*|предлож\w*|улож\w*|готов\w*|заплач\w*|заплат\w*|куплю|возьму|беру|заберу|отдад\w*|уступ\w*|договор\w*|устро\w*|налич\w*|налом|на руках|располага\w*|подойд\w*|небольшой торг|если\s+за|за\s+сколько)\b).{0,35}(?:\d|тысяч|миллион|лям|сотк))|(?:(?:\d|тысяч|миллион|лям|сотк).{0,35}(?:\b(?:бюджет|максимум|макс|потолок|лимит|предел|рублей|налом|наличными|рассчитыва\w*|расчитыва\w*|предлага\w*|предлож\w*|улож\w*|готов\w*|заплач\w*|заплат\w*|куплю|возьму|беру|заберу|отдад\w*|уступ\w*|договор\w*|устро\w*|подойд\w*|могу\s+(?:купить|забрать|отдать|дать))\b))',re.I|re.S)
for cat in sys.argv[1:]:
 print('###',cat)
 for i,r in t[(t.vertical==cat)&(a.target_price=='NONE')].iterrows():
  ms=json.loads(r.payload)
  for j,msg in enumerate(ms):
   if msg['side']:continue
   txt=msg['text']
   if re.search(pat,txt):
    g=m[m.ri==i].sort_values('score',ascending=False)
    if len(g) and g.iloc[0].score>=th[cat]-2.5:continue
    match=pat.search(txt);start=max(0,match.start()-50);end=min(len(txt),match.end()+70)
    print(i,round(g.iloc[0].score,1) if len(g) else -999,repr(txt[start:end].replace('\n',' ')), 'PRE:',ms[j-1]['text'][-50:].replace('\n',' ') if j else '', 'NEXT:',ms[j+1]['text'][:50].replace('\n',' ') if j<len(ms)-1 else '')
