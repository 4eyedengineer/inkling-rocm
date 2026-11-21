#!/usr/bin/env python
"""Build a Hugging Face `tokenizers` tokenizer.json (and chat_template.jinja) for Inkling-2-Mini from the GGUF itself.

  python gguf_tokenizer.py MODEL.gguf OUT_DIR [--verify "text" ...]

The GGUF carries the byte-level BPE vocabulary (200,058 tokens), the 424,413 merges, the token types and the chat
template of the official tokenizer; llama.cpp's `inkling2` pre-tokenizer is the GPT-4o regex below followed by byte-level
mapping.  Parity with the reference tokenizer is checked by tools/check_tokenizer.py, not assumed.
"""
import json, os, struct, sys

PRE_REGEX = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
             r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
             r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def read_gguf_strings(path):
    with open(path, 'rb') as f:
        buf = f.read(96 * 1024 * 1024)
    o = [4]

    def rd(fmt):
        v = struct.unpack_from('<' + fmt, buf, o[0]); o[0] += struct.calcsize('<' + fmt); return v[0]

    def rstr():
        n = rd('Q'); s = buf[o[0]:o[0] + n]; o[0] += n; return s.decode('utf-8', 'replace')

    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    want = {'tokenizer.ggml.tokens', 'tokenizer.ggml.merges', 'tokenizer.ggml.token_type', 'tokenizer.chat_template'}
    out = {}

    def val(t, keep):
        if t == 8:
            s = rstr(); return s
        if t == 9:
            et, n = rd('I'), rd('Q')
            if keep and et == 8:
                return [rstr() for _ in range(n)]
            if keep:
                fmt = {4: 'I', 5: 'i', 0: 'B', 1: 'b'}[et]
                sz = struct.calcsize('<' + fmt)
                arr = list(struct.unpack_from('<' + str(n) + fmt, buf, o[0])); o[0] += n * sz; return arr
            for _ in range(n): val(et, False)
            return None
        v = rd({0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}[t]); return v

    assert buf[:4] == b'GGUF'
    rd('I'); nt, nkv = rd('Q'), rd('Q')
    for _ in range(nkv):
        k = rstr(); t = rd('I')
        out[k] = val(t, k in want)
    return out


def main():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, AddedToken, Regex
    gguf, out_dir = sys.argv[1], sys.argv[2]
    kv = read_gguf_strings(gguf)
    tokens, merges, types = kv['tokenizer.ggml.tokens'], kv['tokenizer.ggml.merges'], kv.get('tokenizer.ggml.token_type')
    print(f'{len(tokens):,} tokens, {len(merges):,} merges, chat template {len(kv.get("tokenizer.chat_template", ""))} chars')
    vocab = {t: i for i, t in enumerate(tokens)}
    pairs = [tuple(m.split(' ', 1)) for m in merges]
    tok = Tokenizer(models.BPE(vocab=vocab, merges=pairs, ignore_merges=True))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(PRE_REGEX), behavior='isolated', invert=False),
                                                 pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    specials = []
    if types:
        for i, ty in enumerate(types):
            if ty in (3, 4):                       # CONTROL / USER_DEFINED: matched in text as single tokens
                specials.append(AddedToken(tokens[i], special=(ty == 3), normalized=False))
    tok.add_special_tokens([s for s in specials if s.special]) if any(s.special for s in specials) else None
    tok.add_tokens([s for s in specials if not s.special])
    os.makedirs(out_dir, exist_ok=True)
    tok.save(os.path.join(out_dir, 'tokenizer.json'))
    open(os.path.join(out_dir, 'chat_template.jinja'), 'w', encoding='utf-8', newline='').write(kv.get('tokenizer.chat_template', ''))
    print('wrote', os.path.join(out_dir, 'tokenizer.json'), f'({len(specials)} special/user-defined tokens)')
    for s in sys.argv[3:]:
        print(repr(s), tok.encode(s).ids[:40])


if __name__ == '__main__':
    main()
