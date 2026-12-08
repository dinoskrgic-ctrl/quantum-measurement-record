#!/usr/bin/env python3
# Build, emulate, submit, fetch and analyse the two experiments.
#   python run_experiment.py emulate A [--ideal] [--phi 0.05] [--shots 4000] [--fake FakeKingston]
#   python run_experiment.py emulate B [--ideal] [--ncirc 200] [--shots 50] [--periods 2] [--n 4]
#   python run_experiment.py submit  A|B --backend ibm_kingston [same options]     (needs an IBM Quantum account, see README_HARDWARE.md)
#   python run_experiment.py fetch   results/<file>.json                              (collects a submitted job when it has finished)
#   python run_experiment.py analyse results/<file>.json
# The emulation uses the same sampler interface as the real device (Qiskit Runtime local testing mode), with the noise model
# that Qiskit Aer builds from the calibration snapshot of an IBM Heron processor: gate errors, T1/T2 on gates and idle
# periods (the circuits are scheduled so that qubits waiting for a mid-circuit measurement decohere), and readout errors.
import os, sys, json, time, argparse, datetime
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import record_hw as hw
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, 'results')

def define(args):
    if args.exp == 'A': ex = hw.experiment_A(n=args.n, T=args.T or 8, seed=args.seed, phi_zz=args.phi)
    elif args.exp == 'B': ex = hw.experiment_B(n=args.n, T=args.T or 12, periods=args.periods, ncirc=args.ncirc, seed=args.seed)
    else: ex = hw.experiment_C(n=args.n, T=args.T or 24, periods=args.periods, ncirc=args.ncirc, seed=args.seed)
    return ex
def to_isa(circuits, backend, schedule):
    """one physical line of qubits for all circuits (chosen by the transpiler from the calibration data), then a light transpile."""
    from qiskit.transpiler import generate_preset_pass_manager
    probe = generate_preset_pass_manager(optimization_level=3, backend=backend, seed_transpiler=11).run(circuits[0])
    layout = probe.layout.initial_index_layout(filter_ancillas=True)
    pm = generate_preset_pass_manager(optimization_level=1, backend=backend, initial_layout=layout, seed_transpiler=11, scheduling_method='alap' if schedule else None)
    isa = pm.run(circuits); two = [g for g in ('cz', 'ecx', 'ecr', 'cx') if g in isa[0].count_ops()]
    return isa, layout, {g: int(isa[0].count_ops()[g]) for g in two}, int(isa[0].depth())
def run(args, real):
    from qiskit_ibm_runtime import SamplerV2
    ex = define(args); os.makedirs(RES, exist_ok=True)
    if real:
        from qiskit_ibm_runtime import QiskitRuntimeService
        service = QiskitRuntimeService(); backend = service.backend(args.backend); bname = backend.name
    else:
        from qiskit_aer import AerSimulator
        if args.ideal: backend = AerSimulator(); bname = 'ideal'
        else:
            import qiskit_ibm_runtime.fake_provider as fp
            fake = getattr(fp, args.fake)(); backend = AerSimulator.from_backend(fake); bname = 'emulated_'+args.fake
    if not real and args.ideal:
        from qiskit import transpile
        isa = transpile(ex['circuits'], backend, optimization_level=1); layout, twoq, depth = list(range(args.n)), {}, int(isa[0].depth())
    else: isa, layout, twoq, depth = to_isa(ex['circuits'], backend, schedule=not real)
    sampler = SamplerV2(mode=backend)
    if real and args.dd: sampler.options.dynamical_decoupling.enable = True
    meta = dict(exp=args.exp, n=args.n, T=ex['T'], seed=args.seed, phi=args.phi, periods=getattr(args, 'periods', None), ncirc=len(isa), shots=args.shots, backend=bname, layout=[int(q) for q in layout],
                two_qubit_gates_per_circuit=twoq, depth=depth, date=datetime.datetime.now().isoformat(timespec='seconds'))
    tag = '%s_%s_%s%s' % (args.exp, bname, time.strftime('%Y%m%d_%H%M%S'), ('_phi%g' % args.phi) if args.phi else ''); path = os.path.join(RES, tag+'.json')
    job = sampler.run(isa, shots=args.shots); meta['job_id'] = job.job_id() if real else 'local'
    print('circuits %d, shots each %d, physical qubits %s, two-qubit gates per circuit %s' % (len(isa), args.shots, meta['layout'], twoq), flush=True)
    if real:
        json.dump(dict(meta=meta, data=None), open(path, 'w')); print('submitted job %s; when it has finished run:  python run_experiment.py fetch %s' % (meta['job_id'], path)); return path
    save(path, meta, job.result()); print('saved', path); analyse(path); return path
def save(path, meta, result):
    data = [result[i].data.rec.get_bitstrings() for i in range(meta['ncirc'])]
    if meta['exp'] == 'A':      # counts are enough
        data = [{b: int(c) for b, c in zip(*np.unique(d, return_counts=True))} for d in data]
    json.dump(dict(meta=meta, data=data), open(path, 'w'))
def fetch(path):
    from qiskit_ibm_runtime import QiskitRuntimeService
    d = json.load(open(path)); job = QiskitRuntimeService().job(d['meta']['job_id']); st = str(job.status()); print('job', d['meta']['job_id'], 'status', st)
    if 'DONE' not in st.upper(): return
    save(path, d['meta'], job.result()); print('saved', path); analyse(path)
def analyse(path):
    d = json.load(open(path)); m = d['meta']
    if m['exp'] == 'A':
        ex = hw.experiment_A(n=m['n'], T=m['T'], seed=m['seed'], phi_zz=m['phi']); rb = {}
        for init, counts in zip(ex['inits'], d['data']):
            bs = [b for b, c in counts.items() for _ in range(c)]; rb[tuple(init)] = hw.records_from_bitstrings(bs, m['T'])
        r = hw.analyse_A(rb); se = r['se']
        print('\nExperiment A, backend %s, %d shots in total (%d initial states), ZZ angle %g' % (m['backend'], r['shots'], len(rb), m['phi']))
        print('  prediction for an ideal matchgate circuit: every odd correlator is zero; statistical error of one correlator %.4f' % se)
        print('  one-point functions <s_t>: %s' % ' '.join('%+.3f' % v for v in r['one_point']))
        print('  largest |<s_t>| = %.4f (%.1f sigma)   largest three-point correlator = %.4f (%.1f sigma)   rms three-point = %.4f (sampling alone: %.4f)' % (r['max_abs_one_point'], r['max_abs_one_point']/se, r['max_abs_three_point'], r['max_abs_three_point']/se, r['rms_three_point'], se))
        print('  chi^2 of all odd correlators = %.0f for %d degrees of freedom' % (r['chi2_odd'], r['dof_odd']))
        print('  asymmetry A = %.4f; sampling floor %.4f +- %.4f' % (r['asymmetry'], r['asymmetry_floor'], r['asymmetry_floor_sd']))
        if 'two_setting_distance' in r: print('  two-setting test, P_0000(s) against P_1111(-s): distance %.4f; sampling floor %.4f +- %.4f' % (r['two_setting_distance'], r['two_setting_floor'], r['two_setting_floor_sd']))
        print('  for scale, the largest two-point correlator (allowed by the symmetry) is %.3f' % r['max_abs_two_point'])
    else:
        mk = hw.experiment_B if m['exp'] == 'B' else hw.experiment_C
        ex = mk(n=m['n'], T=m['T'], periods=m['periods'], ncirc=m['ncirc'], seed=m['seed']); recs = [hw.records_from_bitstrings(b, m['T']) for b in d['data']]
        r = hw.analyse_B(m['n'], ex['all_steps'], recs); N = 2*m['n']
        print('\nExperiment %s, backend %s: %d circuits, %d measured bits, %d qubits, %d brickwork periods between measurements' % (m['exp'], m['backend'], r['circuits'], r['bits'], m['n'], m['periods']))
        print('  estimator          V_hat (N-1)         = %.3f +- %.3f   (law: 1; ideal device at this depth: the model value below)' % (r['Vhat_times_Nm1'], r['Vhat_times_Nm1_se']))
        print('  model              <x_model^2> (N-1)   = %.3f +- %.3f' % (r['model_V_times_Nm1'], r['model_V_times_Nm1_se']))
        print('  record fidelity    V_hat / <x_model^2> = %.3f +- %.3f   (1 for an ideal device at any depth)' % (r['fidelity_Vhat_over_model'], r['fidelity_Vhat_over_model_se']))
        print('  lower bound on the device\'s own predictability, V_dev (N-1) >= %.3f' % (r['Vhat_times_Nm1']**2/r['model_V_times_Nm1']))
        print('  log-loss estimate  I_hat               = %.4f +- %.4f bits per measurement' % (r['Ihat_bits'], r['Ihat_bits_se']))
    json.dump(r, open(path.replace('.json', '_analysis.json'), 'w'), indent=1)
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('mode', choices=['emulate', 'submit', 'fetch', 'analyse']); p.add_argument('exp'); p.add_argument('--n', type=int, default=4); p.add_argument('--T', type=int, default=0)
    p.add_argument('--shots', type=int, default=0); p.add_argument('--seed', type=int, default=2026); p.add_argument('--phi', type=float, default=0.0); p.add_argument('--periods', type=int, default=2)
    p.add_argument('--ncirc', type=int, default=0); p.add_argument('--backend', default='ibm_kingston'); p.add_argument('--fake', default='FakeKingston'); p.add_argument('--ideal', action='store_true'); p.add_argument('--dd', action='store_true')
    a = p.parse_args()
    if a.mode == 'fetch': fetch(a.exp)
    elif a.mode == 'analyse': analyse(a.exp)
    else:
        assert a.exp in ('A', 'B', 'C'); a.shots = a.shots or {'A': 4000, 'B': 50, 'C': 300}[a.exp]; a.ncirc = a.ncirc or {'A': 0, 'B': 200, 'C': 10}[a.exp]; run(a, real=(a.mode == 'submit'))
