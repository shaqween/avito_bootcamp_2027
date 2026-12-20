from diffreview import *
from candidate import PLACE
# rank current answer's risk: support from two models, and plausible alternative candidates
cat=sys.argv[1]; start=int(sys.argv[2]);end=int(sys.argv[3])
rows=[]
for i,g in m.groupby('ri'):
 if t.iloc[i].vertical!=cat:continue
 g=g.sort_values('score',ascending=False).drop_duplicates('x')
 cur=a.target_price[i];b=g.iloc[0]; old=g[g.x==cur]
 cval=old.score.max() if len(old) else -100
 # prioritize potential positive/negative flips or wrong amount, avoid previously changed candidates via flag optional
 rank=abs(float(b.score)-th[cat]) if cur=='NONE' else min(abs(cval-th[cat]), abs(cval-g[g.x!=cur].score.max()) if len(g)>1 else 20)
 rows.append((rank,i,g))
for rank,i,g in sorted(rows,key=lambda r:r[0])[start:end]:
 r=t.iloc[i];ms=json.loads(r.payload); vals=[]
 for mm in g.head(2).itertuples():
  txt=ms[mm.mi]['text']; aa,bb=mm.a,mm.b
  vals.append(f"{mm.x!r}({mm.score:.1f}) [{txt[max(0,aa-45):aa]}«{txt[aa:bb]}»{txt[bb:bb+50]}]")
 mm=g.iloc[0];prev=ms[mm.mi-1]['text'] if mm.mi else '';nxt=ms[mm.mi+1]['text'] if mm.mi+1<len(ms) else ''
 print(i,repr(a.target_price[i]),' | '.join(vals).replace('\n',' '),f'PRE:{prev[-40:]} NEXT:{nxt[:40]}'.replace('\n',' '))
