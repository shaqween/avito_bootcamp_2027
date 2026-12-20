from diffreview import *
kind=sys.argv[1];cat=sys.argv[2];N=int(sys.argv[3]);start=int(sys.argv[4]) if len(sys.argv)>4 else 0
rows=[]
for i,g in m.groupby('ri'):
 if t.iloc[i].vertical!=cat:continue
 cur=a.target_price[i];g=g.sort_values('score',ascending=False).drop_duplicates('x');top=g.iloc[0]
 if kind=='none' and cur=='NONE': rank=-top.score
 elif kind=='price' and cur!='NONE':
  old=g[g.x==cur];rank=old.score.max() if len(old) else -99
 else:continue
 rows.append((rank,i,g))
for rank,i,g in sorted(rows,key=lambda r:r[0])[start:start+N]:
 r=t.iloc[i];ms=json.loads(r.payload);cur=a.target_price[i];mm=g.iloc[0];msg=ms[mm.mi]['text'];aa,bb=mm.a,mm.b
 prev=ms[mm.mi-1]['text'] if mm.mi else '';nxt=ms[mm.mi+1]['text'] if mm.mi+1<len(ms) else ''
 cand=msg[max(0,aa-70):min(bb+75,len(msg))].replace('\n',' ')
 print(i,repr(cur),f'{mm.score:.1f}',repr(mm.x),cand,'|',prev[-45:].replace('\n',' '),'|',nxt[:50].replace('\n',' '))
