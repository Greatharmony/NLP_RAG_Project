import random
import re
from collections import Counter

from retrieval import split_options

#tokens
STOPWORDS = set("""a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further had has have having he
her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now
of off on once only or other our ours ourselves out over own same she should so some such than that the their theirs
them themselves then there these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves following best describes statement true false
question answer option options which""".split())


def _stem(w):
    if len(w) <= 4 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 5:
        w = w[:-3] + "y"
    elif w.endswith(("ches", "shes", "sses", "xes", "zes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is", "ys")):
        w = w[:-1]
    for suf in ("ization", "isation", "ation", "ment"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[:-len(suf)]
    if w.endswith("ing") and len(w) > 6:
        return w[:-3]
    if w.endswith("ed") and len(w) > 5:
        return w[:-2]
    return w

def tokens(text):
    return {_stem(t) for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOPWORDS}


def margin_gate(prompt, chunks):
    _, options = split_options(prompt)
    opt = [t for t in (tokens(o) for _, o in options) if t]
    best = 0.0
    for c in chunks:
        words = tokens(f"{c.get('title') or ''} {c['text']}")
        cov = sorted((len(t & words) / len(t) for t in opt), reverse=True)
        m = cov[0] - cov[1] if len(cov) >= 2 else (cov[0] if cov else 0.0)
        c["margin"] = round(m, 3)
        best = max(best, m)
    return round(best, 3)


#choice shuffling
CROSS_REF = re.compile(r"\b(all|none|both|neither)\s+of\s+the\s+(above|following|options|choices|answers)\b", re.I)
LETTER_REF = re.compile(r"\b[A-J]\s*(?:,|and|or|&)\s*[A-J]\b|\(\s*[A-J]\s*\)\s*(?:,|and|or|&)")

def _safe(f):
    def g(prompt):
        try:
            return f(prompt)
        except ValueError:  
            return False
    g.__name__, g.__doc__ = f.__name__, f.__doc__
    return g

@_safe
def can_shuffle(prompt):
    _, options = split_options(prompt)
    return not any(CROSS_REF.search(o) or LETTER_REF.search(o) for _, o in options)


def permutation(qid, k, n):
    idx = list(range(n))
    if k == 0:
        return idx
    if k == 1:
        return idx[::-1]
    rng = random.Random(f"{qid}-{k}")
    for _ in range(20):
        rng.shuffle(idx)
        if idx != list(range(n)) and idx != list(range(n))[::-1]:
            break
    return idx


def shuffled_prompt(prompt, perm):
    stem, options = split_options(prompt)
    letters = "ABCDEFGHIJ"
    lines = [f"({letters[i]}) {options[j][1]}" for i, j in enumerate(perm)]
    back = {letters[i]: options[j][0] for i, j in enumerate(perm)}
    return stem + "\n" + "\n".join(lines), back


def vote(letters_in_order):
    got = [x for x in letters_in_order if x]
    if not got:
        return None, {}
    cnt = Counter(got)
    top = max(cnt.values())
    winner = next(x for x in got if cnt[x] == top)
    return winner, dict(cnt)
