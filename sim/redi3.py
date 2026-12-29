"""Python 3 port of REDI (Ljubešić, Erjavec, Fišer 2016, LREC; https://github.com/clarinsi/redi,
Apache-2.0): word-level diacritic restoration for Croatian, Serbian and Slovene.

The .tm file is a pickled dict {word without diacritics: {restored form: log-probability}}.
Without the large kenlm language model (as here), each word gets its most probable form;
words not in the lexicon stay as they are. Capital letters are kept.

    from redi3 import Redi
    r = Redi("~/redi/wikitweetweb.hr.tm")
    r.restore("mozes li mi dodati ljubicastu solju")   # -> 'možeš li mi dodati ljubičastu šolju'
    python redi3.py ~/redi/wikitweetweb.hr.tm "daj mi zutu flasu"
"""
import os
import pickle
import re
import sys

TOKEN = re.compile(r"\w+|[^\w\s]+|\s+")


class Redi:
    def __init__(self, tm_path):
        with open(os.path.expanduser(tm_path), "rb") as f:
            # written by Python 2 (protocol 2); keys and values are unicode strings
            self.lexicon = pickle.load(f, encoding="utf-8")

    def word(self, token):
        low = token.lower()
        cands = self.lexicon.get(low)
        if not cands:
            return token
        best = max(cands.items(), key=lambda kv: kv[1])[0]
        # keep the original capitalisation letter by letter, as REDI does
        return "".join(b.upper() if i < len(token) and token[i].isupper() else b
                       for i, b in enumerate(best))

    def restore(self, text):
        return "".join(self.word(t) if t[0].isalnum() else t for t in TOKEN.findall(text))


if __name__ == "__main__":
    r = Redi(sys.argv[1])
    for line in sys.argv[2:] or sys.stdin:
        print(r.restore(line.rstrip("\n")))
