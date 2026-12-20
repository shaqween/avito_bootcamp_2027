import numpy as np


def macro_f1(pred, df, verbose=False):
    """pred: dict chat_id -> str (or 'NONE'); df has chat_id, vertical, target"""
    res = {}
    for v, g in df.groupby('vertical'):
        P = T = C = 0
        for cid, t in zip(g['chat_id'], g['target']):
            p = pred.get(cid, 'NONE')
            if p != 'NONE': P += 1
            if t != 'NONE': T += 1
            if p != 'NONE' and p == t: C += 1
        res[v] = 2 * C / (P + T) if P + T else 1.0
    m = float(np.mean(list(res.values())))
    if verbose: return m, res
    return round(m, 4)
