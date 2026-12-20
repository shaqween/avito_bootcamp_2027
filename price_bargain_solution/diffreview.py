from audit import *
t=pd.read_csv('upload/test.csv',dtype=str,keep_default_na=False);a=pd.read_csv('results/answer_v1.csv',dtype=str,keep_default_na=False)
me=pickle.load(open('features_test.pkl','rb'))[3];s,_,th,_=pickle.load(open('selected_scores.pkl','rb'))
ev,sv,trees=pickle.load(open('full_scores.pkl','rb')); f=np.mean(trees,0)
# Full train+val model; score blended with historical model. Thresholds use previous calibrated values.
z=.65*f+.35*s
# full model thresholds conservative; based on prior review
p,c=evaluate(t,me,z,th)
m=me.assign(score=z,old=s,new=f)
def formatrow(i,g):
 r=t.iloc[i];ms=json.loads(r.payload); vals=[]
 for m in g.drop_duplicates('x').head(3).itertuples():
  txt=ms[m.mi]['text']; aa,bb=m.a,m.b
  vals.append(f"{m.x!r}({m.score:.1f},{m.old:.1f},{m.new:.1f}) [{txt[max(0,aa-55):aa]}«{txt[aa:bb]}»{txt[bb:bb+55]}]")
 m=g.iloc[0];prev=ms[m.mi-1]['text'] if m.mi else '';nxt=ms[m.mi+1]['text'] if m.mi+1<len(ms) else ''
 return f"{i} OLD:{a.target_price[i]!r} NEW:{p[i]!r} "+' | '.join(vals).replace('\n',' ')+f" PRE:{prev[-55:]} NEXT:{nxt[:55]}".replace('\n',' ')
if __name__=='__main__':
 for cat in sys.argv[1:]:
  print('###',cat)
  g=m[m.ri.isin(t.index[t.vertical==cat])].sort_values('score',ascending=False)
  ii=[i for i in t.index[t.vertical==cat] if p[i]!=a.target_price[i]]
  print('diff count',len(ii))
  for i in sorted(ii,key=lambda k:abs(c[k]-th[cat]),reverse=True):
   print(formatrow(i,g[g.ri==i]))
