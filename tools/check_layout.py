#!/usr/bin/env python
"""Compare the tensor index (names, dtypes, shapes) of a converted safetensors file with the official checkpoint's header.

  python -I check_layout.py CONVERTED.safetensors OFFICIAL_HEADER.json
The official header is the first 8 + N bytes of model-00001-of-00001.safetensors (JSON); data/official_meta/st_header.json.
Only `model.llm.*` tensors (the text backbone the engine loads) are compared.
"""
import json, struct, sys

def header(path):
    with open(path, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        return json.loads(f.read(n))

conv = header(sys.argv[1])
if len(sys.argv) > 2 and sys.argv[2].endswith('.json'):
    off = json.load(open(sys.argv[2]))
else:
    off = header(sys.argv[2])
conv = {k: v for k, v in conv.items() if k.startswith('model.llm.')}
off = {k: v for k, v in off.items() if k.startswith('model.llm.')}
missing = sorted(set(off) - set(conv))
extra = sorted(set(conv) - set(off))
bad = [(k, off[k]['dtype'], off[k]['shape'], conv[k]['dtype'], conv[k]['shape']) for k in off if k in conv and (off[k]['dtype'] != conv[k]['dtype'] or off[k]['shape'] != conv[k]['shape'])]
print(f'official model.llm tensors: {len(off)}, converted: {len(conv)}')
print(f'missing in converted : {len(missing)}', missing[:6])
print(f'extra in converted   : {len(extra)}', extra[:6])
print(f'dtype/shape mismatch : {len(bad)}')
for b in bad[:10]:
    print('   ', b)
sys.exit(1 if (missing or extra or bad) else 0)
