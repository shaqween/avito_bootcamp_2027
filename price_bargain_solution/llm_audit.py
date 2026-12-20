"""Prepare price adjudication tasks for a language model and apply cached decisions.
No hidden labels, no external API required for replay. The model's answer must be an
exact buyer-text substring or NONE. Only changed decisions are replayed.
"""
import argparse,csv,json,hashlib
from pathlib import Path
import pandas as pd
from evaluate import read_predictions,validate_spans

PROMPT="""Ты классифицируешь диалоги для задачи извлечения цены торга.
Найди максимальную сумму, которую покупатель сам предложил, назвал бюджетом или явно счёл допустимой. Используй только его сообщения (side=false); сообщения продавца — лишь контекст.
Если покупатель просто процитировал/уточнил цену, отказался из-за её величины, упомянул прошлую покупку или чужую оценку без выраженной готовности купить, верни NONE. Скидка, доставка, залог, доплата при обмене, номер модели, даты и размеры сами по себе не цена покупки.
Если было несколько выраженных предложений, выбери самое высокое, даже если позже покупатель снизил предложение, а продавец отказался. Верхняя граница диапазона. Учитывай разговорные сокращения. Не нормализуй цену: скопируй буквальный фрагмент из сообщения покупателя (регистр, пробелы внутри, единицы, валюта). Не включай слова «за», «до», «максимум» или завершающий знак вопроса. 
Предсказания моделей — только подсказки, они могут ошибаться. Ответь JSON: {"chat_id":"...", "target_price":"...", "reason":"краткое объяснение", "confidence":"high|medium|low"}. Не выдумывай цену. Если варианты не позволяют уверенно исправить прежнее решение, сохраняй его."""
def prepare(data, base, others, path):
    cs=pd.DataFrame({'chat_id':data.chat_id,'base':base.target_price})
    for j,p in enumerate(others):cs[f'model_{j+1}']=p.target_price
    changed=cs.drop(columns='chat_id').nunique(axis=1)>1
    with open(path,'w',encoding='utf-8') as f:
        for i in data.index[changed]:
            row=data.iloc[i]
            obj={'chat_id':row.chat_id,'instruction':PROMPT,'vertical':row.vertical,
                 'model_predictions':cs.iloc[i].drop('chat_id').to_dict(),
                 'messages':json.loads(row.payload)}
            f.write(json.dumps(obj,ensure_ascii=False)+'\n')
    print('Prepared disagreements:',int(changed.sum()))

def apply_decisions(data,base,decisions,path):
    rows=pd.read_csv(decisions,dtype=str,keep_default_na=False)
    if list(rows.columns)[:3]!=['chat_id','previous_price','target_price'] or not rows.chat_id.is_unique:
        raise ValueError('Unexpected decision format or duplicate ID')
    q=dict(zip(base.chat_id,base.target_price))
    for r in rows.itertuples():
        if r.chat_id not in q or q[r.chat_id]!=r.previous_price:
            raise ValueError('Base version mismatch '+r.chat_id)
        q[r.chat_id]=r.target_price
    out=pd.DataFrame({'chat_id':data.chat_id,'target_price':data.chat_id.map(q)})
    validate_spans(out,data)
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    out.to_csv(path,index=False,encoding='utf-8',quoting=csv.QUOTE_MINIMAL)
    read_predictions(path,data)
    print('reviewed changes:',len(rows),'rows:',len(out))
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',default='results/answer_v2.csv')
    p.add_argument('--models',nargs='*',default=['results/answer_v3_auto.csv','results/answer_v3_full.csv'])
    p.add_argument('--prepare',help='Write JSONL for external inference. Keep private.')
    p.add_argument('--apply',help='CSV of changed decisions')
    p.add_argument('--output',default='results/answer_v3_reviewed.csv')
    args=p.parse_args()
    data=pd.read_csv('upload/test.csv',dtype=str,keep_default_na=False)
    b=read_predictions(args.base,data)
    # All exports use test order; assert so selected indices refer to exactly that order.
    b=b.set_index('chat_id').loc[data.chat_id].reset_index()
    if args.prepare:
        others=[read_predictions(x,data).set_index('chat_id').loc[data.chat_id].reset_index() for x in args.models]
        prepare(data,b,others,args.prepare)
    if args.apply:apply_decisions(data,b,args.apply,args.output)
if __name__=='__main__':main()
