import json, math, random, sys, os, time, argparse
import numpy as np, pandas as pd, torch, torch.nn as nn
from transformers import AutoTokenizer, AutoModel
from cands import gen_spans, load

p = argparse.ArgumentParser()
p.add_argument('--model', default='DeepPavlov/rubert-base-cased-conversational')
p.add_argument('--maxlen', type=int, default=384)
p.add_argument('--epochs', type=int, default=2)
p.add_argument('--bs', type=int, default=8)
p.add_argument('--lr', type=float, default=5e-5)
p.add_argument('--out', default='run_bert')
p.add_argument('--train', default='upload/train.csv')
p.add_argument('--extra_train', default='')  # e.g. ../val.csv for final fit
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
dev = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
print('device:', dev, flush=True)
os.makedirs(args.out, exist_ok=True)
tok = AutoTokenizer.from_pretrained(args.model)
args.maxlen = min(args.maxlen, int(tok.model_max_length), 512)
VERT = {'Goods': 'Товары', 'Transport': 'Транспорт', 'Realty': 'Недвижимость', 'Services': 'Услуги'}
SHORT = 200


def build(row):
    msgs = json.loads(row['payload'])
    parts = []  # (text, is_buyer, msg_index)
    cand_msgs = set()
    spans_per = []
    for i, m in enumerate(msgs):
        t = m['text'] or ''
        sp = gen_spans(t) if not m['side'] else []
        spans_per.append(sp)
        if sp: cand_msgs.add(i)
    keep = set(cand_msgs)
    for i in cand_msgs:
        for k in (i - 2, i - 1, i + 1, i + 2):
            if 0 <= k < len(msgs): keep.add(k)
    head = VERT.get(row['vertical'], row['vertical']) + '\n'
    pieces = [head]
    offs = len(head)
    cands = []  # (char_start, char_end, text, msg_idx)
    for i, m in enumerate(msgs):
        t = m['text'] or ''
        if i not in keep and len(t) > SHORT: t = t[:SHORT] + '…'
        pre = ('Продавец: ' if m['side'] else 'Покупатель: ')
        base = offs + len(pre)
        for s, e in spans_per[i]:
            cands.append((base + s, base + e, m['text'][s:e], i))
        line = pre + t + '\n'
        pieces.append(line); offs += len(line)
    return ''.join(pieces), cands


def encode(row, label=None):
    text, cands = build(row)
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True, truncation=False)
    ids = enc['input_ids']; om = enc['offset_mapping']
    # char -> token
    c2t = {}
    for ti, (a, b) in enumerate(om):
        for c in range(a, b): c2t.setdefault(c, ti)
    L = args.maxlen
    if len(ids) > L:
        # choose window covering the most candidates: keep last part if candidates there; simple: center on last candidate group
        ctoks = [c2t.get(s) for s, e, _, _ in cands if c2t.get(s) is not None]
        if ctoks:
            lo = max(0, min(max(ctoks) - L + 20, max(0, min(ctoks) - 50)))
        else:
            lo = len(ids) - L
        lo = max(1, lo)
        hi = min(len(ids) - 1, lo + L - 2)
        sel = [0] + list(range(lo, hi)) + [len(ids) - 1]
        remap = {o: n for n, o in enumerate(sel)}
        ids = [ids[k] for k in sel]
    else:
        remap = None
    cs, ce, ctext, cmsg = [], [], [], []
    seen = {}
    for s, e, t, mi in cands:
        a = c2t.get(s); b = c2t.get(e - 1)
        if a is None or b is None: continue
        if remap is not None:
            if a not in remap or b not in remap: continue
            a, b = remap[a], remap[b]
        cs.append(a); ce.append(b); ctext.append(t); cmsg.append(mi)
    pos = [k for k, t in enumerate(ctext) if label is not None and t == label]
    return dict(ids=ids, cs=cs, ce=ce, ctext=ctext, cmsg=cmsg, pos=pos)


class M(nn.Module):
    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        h = self.enc.config.hidden_size
        self.span = nn.Sequential(nn.Linear(3 * h, h), nn.GELU(), nn.Linear(h, 1))
        self.none = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))

    def forward(self, ids, att, batch):
        H = self.enc(input_ids=ids, attention_mask=att).last_hidden_state
        outs = []
        for bi, ex in enumerate(batch):
            hn = self.none(H[bi, 0]).view(1)
            if ex['cs']:
                cs = torch.tensor(ex['cs'], device=H.device); ce = torch.tensor(ex['ce'], device=H.device)
                hs, he = H[bi, cs], H[bi, ce]
                sc = self.span(torch.cat([hs, he, hs * he], -1)).view(-1)
                outs.append(torch.cat([hn, sc]))
            else:
                outs.append(hn)
        return outs


def collate(batch):
    L = max(len(b['ids']) for b in batch)
    ids = torch.full((len(batch), L), tok.pad_token_id); att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, b in enumerate(batch):
        ids[i, :len(b['ids'])] = torch.tensor(b['ids']); att[i, :len(b['ids'])] = 1
    return ids, att


def run_pred(model, exs, bs=16):
    model.eval(); res = []
    order = sorted(range(len(exs)), key=lambda i: len(exs[i]['ids']))
    out = [None] * len(exs)
    with torch.no_grad():
        for k in range(0, len(order), bs):
            idx = order[k:k + bs]; batch = [exs[i] for i in idx]
            ids, att = collate(batch)
            lo = model(ids.to(dev), att.to(dev), batch)
            for i, l in zip(idx, lo):
                out[i] = torch.log_softmax(l.float(), 0).cpu().numpy()
    return out


def main():
    tr = load(args.train)
    if args.extra_train: tr = pd.concat([tr, load(args.extra_train)])
    va = load('upload/val.csv'); te = load('upload/test.csv')
    t0 = time.time()
    trx = []
    for _, r in tr.iterrows():
        ex = encode(r, r['target'])
        if r['target'] != 'NONE' and not ex['pos']: continue
        trx.append(ex)
    vax = [encode(r, r['target']) for _, r in va.iterrows()]
    tex = [encode(r) for _, r in te.iterrows()]
    print('encoded', len(trx), len(vax), len(tex), time.time() - t0, 'maxlen', max(len(e['ids']) for e in trx), flush=True)
    model = M(args.model).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * math.ceil(len(trx) / args.bs)
    wu = 0.06 * steps
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: s / wu if s < wu else max(0.0, (steps - s) / (steps - wu)))
    step = 0
    for ep in range(args.epochs):
        model.train()
        # bucket by length
        idx = list(range(len(trx))); random.shuffle(idx)
        chunks = [sorted(idx[i:i + args.bs * 50], key=lambda j: len(trx[j]['ids'])) for i in range(0, len(idx), args.bs * 50)]
        batches = [c[i:i + args.bs] for c in chunks for i in range(0, len(c), args.bs)]
        random.shuffle(batches)
        tl = 0; t0 = time.time()
        for bn, bidx in enumerate(batches):
            batch = [trx[i] for i in bidx]
            ids, att = collate(batch)
            lo = model(ids.to(dev), att.to(dev), batch)
            loss = 0
            for ex, l in zip(batch, lo):
                lsm = torch.log_softmax(l.float(), 0)
                if ex['pos']:
                    loss = loss - torch.logsumexp(lsm[[p + 1 for p in ex['pos']]], 0)
                else:
                    loss = loss - lsm[0]
            loss = loss / len(batch)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sch.step(); step += 1
            tl += loss.item()
            if bn % 200 == 0: print(ep, bn, len(batches), round(tl / (bn + 1), 4), round(time.time() - t0), flush=True)
        vp = run_pred(model, vax)
        save_preds(vp, vax, va, f'{args.out}/val_ep{ep}.json')
        print('epoch', ep, 'val', quick_eval(vp, vax, va), flush=True)
        tp = run_pred(model, tex)
        save_preds(tp, tex, te, f'{args.out}/test_ep{ep}.json')
    tp = run_pred(model, tex)
    save_preds(tp, tex, te, f'{args.out}/test.json')
    torch.save(model.state_dict(), f'{args.out}/model.pt')


def save_preds(preds, exs, df, path):
    out = {}
    for (cid, p, ex) in zip(df['chat_id'], preds, exs):
        out[cid] = {'none': float(p[0]), 'cands': [[t, float(s), int(m)] for t, s, m in zip(ex['ctext'], p[1:], ex['cmsg'])]}
    json.dump(out, open(path, 'w'), ensure_ascii=False)


def quick_eval(preds, exs, df):
    from evalf import macro_f1
    pr = {}
    for cid, p, ex in zip(df['chat_id'], preds, exs):
        if len(p) > 1 and np.max(p[1:]) > p[0]:
            pr[cid] = ex['ctext'][int(np.argmax(p[1:]))]
        else:
            pr[cid] = 'NONE'
    return macro_f1(pr, df)


if __name__ == '__main__':
    main()
