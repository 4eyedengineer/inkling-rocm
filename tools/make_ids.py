import re, sys
ids = [int(x) for x in re.findall(r'\d+', open(sys.argv[1]).read())]
n = int(sys.argv[2]); out = sys.argv[3]
seq = (ids * (n // len(ids) + 1))[:n]
open(out, 'w').write(' '.join(map(str, seq)) + '\n')
print(len(seq), 'tokens ->', out)
