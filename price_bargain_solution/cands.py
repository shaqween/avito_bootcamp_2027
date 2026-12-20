import re, json

NUMW = r'(?:ноль|один|одну|одна|два|две|двух|три|трех|трёх|четыре|пять|шесть|семь|восемь|девять|десять|одиннадцать|двенадцать|тринадцать|четырнадцать|пятнадцать|шестнадцать|семнадцать|восемнадцать|девятнадцать|двадцать|тридцать|сорок|пятьдесят|шестьдесят|семьдесят|восемьдесят|девяносто|сто|двести|триста|четыреста|пятьсот|шестьсот|семьсот|восемьсот|девятьсот|трехсот|трёхсот|пятисот|тысяч\w*|тыщ\w*|миллион\w*|милион\w*|мильон\w*|лям\w*|сотк\w*|сотен|сотня|полтинник\w*|полтос|полтора|полторы|пол|полмиллиона|десятк\w*|пятер\w*|пятёр\w*|единичк\w*|пару|пара|двестиписят|\w*сят|\w*десят|\w*сот)'
TOK = re.compile(r'\d+|[A-Za-zА-Яа-яЁё]+|\s+|.', re.S)
NUMW_RE = re.compile('^' + NUMW + '$', re.I)


def tokenize(text):
    return [(m.start(), m.end(), m.group(0)) for m in TOK.finditer(text)]


def is_num(t):
    return t.isdigit() or bool(NUMW_RE.match(t))


def gen_spans(text, max_tok=12):
    """Return list of (start, end) char spans: start at a number token (digit/numword),
    end after a non-space token, length <= max_tok tokens, must contain at least one digit or numword."""
    toks = tokenize(text)
    out = []
    n = len(toks)
    for i, (s, e, t) in enumerate(toks):
        if not is_num(t):
            continue
        # avoid starting inside a number like 1(2)3 -- previous token is digit
        for j in range(i, min(n, i + max_tok)):
            tj = toks[j][2]
            if tj.isspace():
                if '\n' in tj:
                    break
                continue
            if j > i and tj in '?!;:()"«»' :
                break
            out.append((s, toks[j][1]))
    return out


def load(path):
    import pandas as pd
    return pd.read_csv(path, dtype=str, keep_default_na=False)
