#!/usr/bin/env python
"""Parity of the GGUF-derived tokenizer.json with the reference tokenizer (llama-tokenize ids saved to a file).
  python check_tokenizer.py TOKENIZER.json TEXT.txt REF_IDS.txt
"""
import re, sys
from tokenizers import Tokenizer
tok = Tokenizer.from_file(sys.argv[1])
text = open(sys.argv[2], encoding='utf-8').read()
ref = [int(x) for x in re.findall(r'\d+', open(sys.argv[3]).read())]
got = tok.encode(text).ids
print(f'reference {len(ref):,} tokens, tokenizers {len(got):,} tokens')
n = min(len(ref), len(got))
bad = next((i for i in range(n) if ref[i] != got[i]), None)
print('IDENTICAL' if bad is None and len(ref) == len(got) else f'first mismatch at token {bad}')
if bad is not None:
    print(' ref :', ref[max(0, bad - 3):bad + 5]); print(' got :', got[max(0, bad - 3):bad + 5])
    sys.exit(1)
