import json, collections, sys
R = collections.defaultdict(list); M = collections.defaultdict(list)
for l in open(sys.argv[1]):
    try: r = json.loads(l)
    except: continue
    R[(r['N'], r['model'], r['dt'])].append((r['F'], r['V1_over_typ']))
for f in sys.argv[2:]:
    for l in open(f):
        r = json.loads(l)
        if r['eta'] == 1.0 and r['eps'] == 0.0 and r['model'] in ('GUE', 'SYK4'): M[(r['N'], r['model'], r['dt'])].append(r['V_over_eta2pred'])
print('N model dt | 1+F | V1(one-step exact) | measured stationary')
for k in sorted(R):
    F = sum(x[0] for x in R[k])/len(R[k]); V1 = sum(x[1] for x in R[k])/len(R[k])
    m = M.get(k); ms = '%.3f' % (sum(m)/len(m)) if m else '-'
    print(k[0], k[1], k[2], '| %.3f | %.3f | %s' % (1+F, V1, ms))
