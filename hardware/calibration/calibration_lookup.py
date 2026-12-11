"""Read-only lookup of ibm_kingston calibration (backend properties) at the time of
the 7 Dec 2026 jobs. Submits nothing; uses no device time."""
import json, statistics, traceback, os
from qiskit_ibm_runtime import QiskitRuntimeService

JOBS = ["dcbii286hquc73a95f30", "dcbiiasaia7s73et0geg", "dcbiodg6hquc73a95nn0"]
QUBITS = [55, 59, 74, 75]
KEYS = ["prob_meas0_prep1", "prob_meas1_prep0", "readout_error", "T1", "T2", "readout_length"]
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "calibration_kingston_2026-12-07.json")
log = {"jobs": {}, "current": None, "errors": []}


def qdict(props, q):
    d = {}
    for p in props.qubits[q]:
        d[p.name] = {"value": p.value, "unit": p.unit, "date": p.date.isoformat() if p.date else None}
    return d


def summarize(props, label):
    out = {"last_update_date": str(props.last_update_date), "qubits": {}, "summary": {}}
    print(f"\n=== {label} | backend {props.backend_name} | last_update_date {props.last_update_date} ===")
    print(f"{'q':>3} " + " ".join(f"{k:>22}" for k in KEYS))
    for q in QUBITS:
        d = qdict(props, q)
        out["qubits"][q] = {k: d.get(k) for k in KEYS}
        row = []
        for k in KEYS:
            v = d.get(k)
            row.append(f"{v['value']:.4g} {v['unit'] or ''}".strip() if v else "n/a")
        print(f"{q:>3} " + " ".join(f"{r:>22}" for r in row))
        print("    dates: " + "; ".join(f"{k}={d[k]['date']}" for k in KEYS if k in d))
    n = len(props.qubits)
    ro, p01, p10, asym = {}, {}, {}, []
    for q in range(n):
        d = qdict(props, q)
        if "readout_error" in d and d["readout_error"]["value"] is not None:
            ro[q] = d["readout_error"]["value"]
        if "prob_meas0_prep1" in d and "prob_meas1_prep0" in d:
            a, b = d["prob_meas0_prep1"]["value"], d["prob_meas1_prep0"]["value"]
            if a is not None and b is not None:
                p01[q] = a; p10[q] = b; asym.append(a - b)
    s = {
        "n_qubits": n,
        "median_readout_error": statistics.median(ro.values()) if ro else None,
        "median_p01_minus_p10": statistics.median(asym) if asym else None,
        "median_prob_meas0_prep1": statistics.median(p01.values()) if p01 else None,
        "median_prob_meas1_prep0": statistics.median(p10.values()) if p10 else None,
    }
    for q in QUBITS:
        if q in ro:
            s[f"rank_q{q}_readout_error"] = f"{sorted(ro, key=ro.get, reverse=True).index(q)+1} of {len(ro)} (1=worst)"
        if q in p01:
            s[f"rank_q{q}_prob_meas0_prep1"] = f"{sorted(p01, key=p01.get, reverse=True).index(q)+1} of {len(p01)} (1=worst)"
    out["summary"] = s
    for k, v in s.items():
        print(f"  {k}: {v}")
    return out


service = QiskitRuntimeService()
for jid in JOBS:
    entry = {}
    try:
        job = service.job(jid)
        entry["creation_date"] = str(job.creation_date)
        entry["backend"] = job.backend().name
        try:
            m = job.metrics()
            entry["timestamps"] = m.get("timestamps")
        except Exception as e:
            entry["metrics_error"] = repr(e)
        print(f"\nJob {jid}: created {job.creation_date}, backend {entry['backend']}, timestamps {entry.get('timestamps')}")
        props, src = None, None
        try:
            props = job.properties()
            src = "job.properties()"
        except Exception as e:
            entry["job_properties_error"] = repr(e)
            print(f"  job.properties() failed: {e!r}")
        if props is None:
            try:
                props = service.backend("ibm_kingston").properties(datetime=job.creation_date)
                src = "backend.properties(datetime=creation_date)"
            except Exception as e:
                entry["backend_properties_datetime_error"] = repr(e)
                print(f"  backend.properties(datetime=...) failed: {e!r}")
        entry["source"] = src
        if props is not None:
            print(f"  source: {src}")
            entry.update(summarize(props, f"job {jid}"))
    except Exception as e:
        entry["error"] = traceback.format_exc()
        print(f"Job {jid} ERROR:\n{entry['error']}")
    log["jobs"][jid] = entry

try:
    log["current"] = summarize(service.backend("ibm_kingston").properties(), "CURRENT properties")
except Exception as e:
    log["errors"].append(traceback.format_exc())
    print("current properties ERROR:", repr(e))

with open(OUT, "w") as f:
    json.dump(log, f, indent=2, default=str)
print(f"\nSaved {OUT}")
