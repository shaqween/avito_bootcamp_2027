import re,json
from functools import lru_cache
import sys
from cands import NUMW,NUMW_RE
WS=r'[^\S\r\n]'
TOK=re.compile(r'\d+|[a-zа-яё]+|[^\S\r\n]+|.',re.I)
UNIT=re.compile(r'(?:р|ру|ру[бп](?:л(?:ей|я|ь|е|ёв|ев)?)?|рубли|рэ|рр|ряб|т|ты|тр|т[ыи]с[ячщч]?\w*|тыщ\w*|тысяч\w*|тысч|тыч|тсч|тыр\w*|тч|тим|тым|тисич|к|кк|k|kk|м|мл|млн|мил\w*|миль\w*|лям\w*|лимон\w*|л|ку|ооо|ooo|o|о|доллар\w*|дирхам\w*|лур|сот\w*|мес(?:яц\w*)?|час|сутки|квадрат|м2|кв|кг|ндс|рубль|евро|₽|€|\$|чик|цены|цену|нал|максимум|потолок|штук|счетчики|коммуналка|ток|рт|мр|тиш|ть|куб|ежемесячный|креди|за|в|человека|суточно|н|и|лн|ҳазор|месяц)',re.I)
EXTRA_NUM=re.compile(r'(?:дво[еих]|дв[аеу]|одн\w*|лимон\w*|тыс|полцены|девяти|восьми|семи|шести|пяти|четыр[её]х|сотк\w*|четвер\w*|пары|пят[её]р\w*|пятьсят)',re.I)
PUNC=set(".,-–—/:+'’@")
PLACE=re.compile(r'<[A-Z_]+(?:-#\d+)?>|\\u[0-9a-fA-F]{4}|https?://\S+')
def isnum(t): return t.isdigit() or bool(NUMW_RE.fullmatch(t) or EXTRA_NUM.fullmatch(t))
def isunit(t):return bool(UNIT.fullmatch(t))
def gen(t):
    masked=list(t)
    for m in PLACE.finditer(t):
        masked[m.start():m.end()]=' '*(m.end()-m.start())
    ts=[(m.start(),m.end(),m.group()) for m in TOK.finditer(''.join(masked))]
    out=[]
    for i,(s,e,word) in enumerate(ts):
        if not isnum(word):continue
        for j in range(i,min(i+15,len(ts))):
            a,b,w=ts[j]
            if '\n' in w or '\r' in w:break
            if w.isspace():continue
            if j>i and not (isnum(w) or isunit(w) or w in PUNC):break
            if w not in PUNC and w not in ['+']:out.append((s,b))
            # terminal dot (uncommon annotation)
            if w=='.' and j>i and (isunit(ts[j-1][2]) or (i+2<j and ts[j-1][2].isdigit())):out.append((s,b))
    return list(dict.fromkeys(out))
if __name__=='__main__':
 import pandas as pd
 for name in ['train','val']:
    df=pd.read_csv('upload/'+name+'.csv',dtype=str,keep_default_na=False)
    miss=[]; total=0; counts=[]
    for r in df.itertuples():
        cs=[m['text'][s:e] for m in json.loads(r.payload) if not m['side'] and m['text'] for s,e in gen(m['text'])]
        counts.append(len(cs))
        if r.target!='NONE':
            total+=1
            if r.target not in cs:miss.append(r)
    print(name, 'total candidates',sum(counts),'recall',1-len(miss)/total,'miss',len(miss))
    for r in miss[:80]: print(repr(r.target), r.payload[:180])
