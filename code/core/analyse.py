import json, numpy as np, collections
st = {}
for l in open('results_t12b_ext.jsonl'):
    r = json.loads(l); st[(r['model'], r['N'], r['seed'])] = r
g = {}
for l in open('results_t12_ext.jsonl'):
    r = json.loads(l); Q = r['N']//2; g[(r['model'], r['N'], r['seed'])] = 1-2**(-2*r['lin'][str(4*Q)])
rows = collections.defaultdict(list)
for k, r in st.items():
    if k in g: rows[(k[0], k[1])].append((r['I'], r['V'], g[k]/r['V'], r['drift'], r['I_early']))
out = []
print("model  N   D     I_stat (mean±sd)      D*I    early/stat   2-pt share R2/V (mean±sd)  max|drift|  n")
for m in ['SYK2', 'SYK4', 'SYK4nd', 'SYK6', 'GUE']:
    for N in range(8, 23, 2):
        v = np.array(rows.get((m, N), []))
        if len(v) == 0: continue
        D = 2**(N//2); I = v[:, 0]; sh = v[:, 2]
        print(f"{m:5s} {N:2d} {D:5d}  {I.mean():.5f}±{I.std():.5f}  {D*I.mean():6.2f}   {np.mean(v[:,4]/v[:,0]):.2f}       {sh.mean()*100:5.1f}±{sh.std()*100:4.1f}%       {np.abs(v[:,3]).max()*100:4.1f}%   {len(v)}")
        out.append(dict(model=m, N=N, I=I.mean(), I_sd=I.std(), share=sh.mean(), share_sd=sh.std(), n=len(v)))
    Ns = np.array([o['N'] for o in out if o['model'] == m]); Is = np.array([o['I'] for o in out if o['model'] == m])
    sel = Ns >= 14
    print(f"  {m}: fit N>=14  I ~ D^{np.polyfit(Ns[sel]*np.log(2)/2, np.log(Is[sel]), 1)[0]:.2f};  I ~ N^{np.polyfit(np.log(Ns[sel]), np.log(Is[sel]), 1)[0]:.2f}")
f = collections.defaultdict(list)
for l in open('results_t1c_ext.jsonl'):
    r = json.loads(l); f[r['N']].append((r['I'], r['R2']/r['V'], r['drift']))
print("free fermions (Gaussian, exact):")
for N, v in sorted(f.items()):
    v = np.array(v); print(f"  N={N:3d}  I={v[:,0].mean():.5f}±{v[:,0].std():.5f}  N*I={N*v[:,0].mean():.3f}  2-pt share {v[:,1].mean()*100:.1f}±{v[:,1].std()*100:.1f}%  n={len(v)}")
Ns = np.array(sorted(f)); Is = np.array([np.mean([x[0] for x in f[N]]) for N in Ns]); sel = Ns >= 24
if sel.sum() > 1: print(f"  free: fit N>=24  I ~ N^{np.polyfit(np.log(Ns[sel]), np.log(Is[sel]), 1)[0]:.2f}")
json.dump(out, open('summary_ext.json', 'w'), indent=1)
