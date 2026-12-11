#!/usr/bin/env python3
"""Independent readout check for the outcome-reversal test (experiment A), on chosen physical qubits.

The paper infers from the symmetry test that physical qubit 74 reports 0 for a true 1 more often than 1 for a true 0,
by 1.35% (Sec. VI A), and lists the direct calibration as an open test (Table I, Scope). This script measures it.

  python contrib/hw_readout_check.py calib   --when 2026-12-07T16:59 [--layout 55,59,75,74]   # no QPU time: stored calibration
  python contrib/hw_readout_check.py emulate [--layout 55,59,75,74]                            # local, FakeKingston noise
  python contrib/hw_readout_check.py submit  [--layout 55,59,75,74 | --like hardware/results/A_....json]
  python contrib/hw_readout_check.py fetch   contrib/data/hw/<file printed by submit>.json
  python contrib/hw_readout_check.py analyse contrib/data/hw/<file>.json [--compare hardware/results/A_..._analysis.json]

Circuits (no two-qubit gates):
  single   : all qubits prepared in 0 or in 1, ONE qubit measured (2 n circuits). Gives P(1|0) and P(0|1) of each qubit
             with the same mid-circuit `measure` instruction as experiment A and no waiting.
  protocol : the 2^n basis states and the T cyclic measurements of experiment A with the gates removed. Gives the error
             of each of the T measurements including the waiting during earlier measurements.
  A        : the 16 circuits of experiment A itself (seed 2026, as in the paper), so that the symmetry test and the
             direct check share one job, the same physical qubits and the same calibration (omit with --no-A).
Prediction to test: P(0|1) - P(1|0) = 1.35% on physical qubit 74 (first visit 1.6%, second 1.1%), and compatible
with zero on 55, 59, 75. For a maximally mixed input the mean outcome is <s> = P(0|1) - P(1|0).
`submit` does not run anything on the device beyond one sampler job; nothing here was run on hardware by the author
of this script, only on the emulator.
"""
import argparse, datetime, itertools, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, 'hardware'))
import record_hw as hw
RES = os.path.join(HERE, 'data', 'hw')

def circuits(n, T, with_A=True, seed=2026):
    from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
    out = []
    for q in range(n):
        for b in (0, 1):
            qr = QuantumRegister(n, 'q'); c = ClassicalRegister(1, 'rec'); qc = QuantumCircuit(qr, c, name='single_q%d_b%d' % (q, b))
            if b: qc.x(range(n))
            qc.barrier(); qc.measure(q, c[0]); out.append((dict(kind='single', q=q, b=b), qc))
    steps = [([], t % n) for t in range(T)]
    for bits in itertools.product([0, 1], repeat=n):
        out.append((dict(kind='protocol', bits=list(bits)), hw.build_circuit(n, steps, bits, name='prot_' + ''.join(map(str, bits)))))
    if with_A:                                # experiment A itself (paper: n = 4, T = 8, seed 2026), same job and qubits
        ex = hw.experiment_A(n=n, T=T, seed=seed)
        for bits, qc in zip(ex['inits'], ex['circuits']): out.append((dict(kind='A', bits=list(bits)), qc))
    return out

def run(a, real):
    from qiskit.transpiler import generate_preset_pass_manager
    from qiskit_ibm_runtime import SamplerV2
    n = len(a.layout); cs = circuits(n, a.T, with_A=not a.no_A); os.makedirs(RES, exist_ok=True)
    if real:
        from qiskit_ibm_runtime import QiskitRuntimeService
        backend = QiskitRuntimeService().backend(a.backend); bname = backend.name
    else:
        from qiskit_aer import AerSimulator
        import qiskit_ibm_runtime.fake_provider as fp
        backend = AerSimulator.from_backend(getattr(fp, a.fake)()); bname = 'emulated_' + a.fake
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=a.layout, seed_transpiler=11, scheduling_method=None if real else 'alap')
    isa = pm.run([qc for _, qc in cs]); sampler = SamplerV2(mode=backend)
    shots = [a.shots]*len(cs)          # the sampler requires the same number of shots for every circuit of a job
    job = sampler.run(isa, shots=a.shots)
    meta = dict(exp='readout_check', n=n, T=a.T, layout=a.layout, backend=bname, circuits=[m for m, _ in cs], shots=shots, date=datetime.datetime.now().isoformat(timespec='seconds'), job_id=job.job_id() if real else 'local')
    path = os.path.join(RES, 'readout_%s_%s.json' % (bname, time.strftime('%Y%m%d_%H%M%S')))
    twoq = sorted({sum(v for g, v in c.count_ops().items() if g in ('cz', 'ecr', 'cx', 'ecx')) for c in isa})
    print('%d circuits, %d shots in total, physical qubits %s, two-qubit gates per circuit %s' % (len(isa), sum(shots), a.layout, twoq), flush=True)
    if real:
        json.dump(dict(meta=meta, data=None), open(path, 'w')); print('submitted job %s; when it has finished run:  python contrib/hw_readout_check.py fetch %s' % (meta['job_id'], path)); return
    save(path, meta, job.result()); analyse(path, a.compare)

def save(path, meta, result):
    data = []
    for i in range(len(meta['circuits'])):
        b, c = np.unique(result[i].data.rec.get_bitstrings(), return_counts=True); data.append({k: int(v) for k, v in zip(b, c)})
    json.dump(dict(meta=meta, data=data), open(path, 'w')); print('saved', path)

def fetch(path, compare):
    from qiskit_ibm_runtime import QiskitRuntimeService
    d = json.load(open(path)); job = QiskitRuntimeService().job(d['meta']['job_id']); st = str(job.status()); print('job', d['meta']['job_id'], 'status', st)
    if 'DONE' in st.upper(): save(path, d['meta'], job.result()); analyse(path, compare)

def analyse(path, compare=None):
    d = json.load(open(path)); m = d['meta']; n, T, lay = m['n'], m['T'], m['layout']; out = dict(layout=lay, single=[], protocol=[])
    def rate(k, N): p = k/N; return p, np.sqrt(max(p*(1-p), 1/N**2)/N)
    print('\nReadout check on %s, physical qubits %s' % (m['backend'], lay))
    print('single measurements (no waiting):   qubit   P(1|0)             P(0|1)             P(0|1) - P(1|0)')
    cnt = {}
    for c, dat in zip(m['circuits'], d['data']):
        if c['kind'] == 'single': cnt[(c['q'], c['b'])] = (dat.get('1', 0), sum(dat.values()))
    for q in range(n):
        p10, e10 = rate(*cnt[(q, 0)]); k1, N1 = cnt[(q, 1)]; p01, e01 = rate(N1 - k1, N1); a, ea = p01 - p10, np.hypot(e01, e10)
        out['single'].append(dict(physical=lay[q], p10=p10, p01=p01, asym=a, asym_se=ea))
        print('                                     %5d   %.4f +- %.4f   %.4f +- %.4f   %+.4f +- %.4f  (%.1f sigma)' % (lay[q], p10, e10, p01, e01, a, ea, a/ea))
    wrong = np.zeros((T, 2)); tot = np.zeros((T, 2))
    for c, dat in zip(m['circuits'], d['data']):
        if c['kind'] != 'protocol': continue
        for bs, k in dat.items():
            rec = [int(ch) for ch in bs[::-1][:T]]            # classical bit 0 is printed rightmost
            for t in range(T): b = c['bits'][t % n]; tot[t, b] += k; wrong[t, b] += k*(rec[t] != b)
    print('experiment-A protocol without gates: step  qubit   P(1|0)    P(0|1)    <s> = P(0|1) - P(1|0)' + ('    experiment A <s_t>' if compare else ''))
    one = json.load(open(compare)).get('one_point') if compare else None
    for t in range(T):
        p10, e10 = rate(wrong[t, 0], tot[t, 0]); p01, e01 = rate(wrong[t, 1], tot[t, 1]); a, ea = p01 - p10, np.hypot(e01, e10)
        out['protocol'].append(dict(t=t, physical=lay[t % n], p10=p10, p01=p01, asym=a, asym_se=ea))
        print('                                     %4d  %5d   %.4f    %.4f    %+.4f +- %.4f' % (t + 1, lay[t % n], p10, p01, a, ea) + (('        %+.4f' % one[t]) if one else ''))
    Arec = [(c, dat) for c, dat in zip(m['circuits'], d['data']) if c['kind'] == 'A']
    if Arec:
        tot1 = np.zeros(T); N = 0
        for c, dat in Arec:
            for bs, k in dat.items(): tot1 += k*(1 - 2*np.array([int(ch) for ch in bs[::-1][:T]])); N += k
        one_new = tot1/N; se = 1/np.sqrt(N); out['A_one_point'] = [float(v) for v in one_new]; out['A_shots'] = int(N)
        print('experiment A in the same job (%d records): <s_t> = %s  (+- %.4f each)' % (N, ' '.join('%+.4f' % v for v in one_new), se))
        print('  step by step against the single-measurement asymmetry of the measured qubit:')
        for t in range(T):
            sg = out['single'][t % n]; print('    step %d, qubit %3d: <s_t> = %+.4f +- %.4f   P(0|1) - P(1|0) = %+.4f +- %.4f' % (t + 1, lay[t % n], one_new[t], se, sg['asym'], sg['asym_se']))
    print('paper (7 Dec 2026): <s_t> = +0.0158 and +0.0112 (+- 0.0020) at steps 4 and 8, physical qubit 74; one-parameter fit 1.35%; other steps compatible with zero')
    json.dump(out, open(path.replace('.json', '_analysis.json'), 'w'), indent=1)

def calib(a):
    """Stored calibration of the backend at a given time. Uses the account, but no QPU time."""
    from qiskit_ibm_runtime import QiskitRuntimeService
    when = datetime.datetime.fromisoformat(a.when) if a.when else None
    p = QiskitRuntimeService().backend(a.backend).properties(datetime=when)
    print('%s calibration, requested time %s' % (a.backend, a.when or 'now'))
    for q in a.layout:
        qp = p.qubit_property(q); g = lambda k: qp.get(k, (float('nan'), None))
        p01, p10 = g('prob_meas0_prep1')[0], g('prob_meas1_prep0')[0]
        print('  qubit %3d: P(0|1) = %.4f, P(1|0) = %.4f, difference %+.4f, readout error %.4f, T1 = %.0f us, calibrated %s' % (q, p01, p10, p01 - p10, g('readout_error')[0], g('T1')[0]*1e6, g('prob_meas0_prep1')[1]))

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=['calib', 'emulate', 'submit', 'fetch', 'analyse']); p.add_argument('file', nargs='?')
    p.add_argument('--layout', default='55,59,75,74', help='physical qubits, in the order of the logical qubits of experiment A')
    p.add_argument('--like', help='result file of an experiment-A job: use its physical qubits (meta.layout)')
    p.add_argument('--T', type=int, default=8); p.add_argument('--shots', type=int, default=4000, help='shots per circuit (24 circuits for four qubits)')
    p.add_argument('--no-A', action='store_true', help='leave out the 16 circuits of experiment A'); p.add_argument('--backend', default='ibm_kingston'); p.add_argument('--fake', default='FakeKingston'); p.add_argument('--when'); p.add_argument('--compare')
    a = p.parse_args(); a.layout = json.load(open(a.like))['meta']['layout'] if a.like else [int(x) for x in a.layout.split(',')]
    if a.mode == 'calib': calib(a)
    elif a.mode == 'fetch': fetch(a.file, a.compare)
    elif a.mode == 'analyse': analyse(a.file, a.compare)
    else: run(a, real=(a.mode == 'submit'))
