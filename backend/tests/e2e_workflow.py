"""End-to-end workflow check against a running API.

Usage: python tests/e2e_workflow.py path/to/student_data.csv [http://localhost:8000]

Follows the project workflow: login -> upload -> preview -> students -> run every model ->
read every result -> HMM decode -> comparison -> analytics -> every report in every format ->
role checks. Prints a summary of key numbers and exits non-zero on the first failure.
"""
import sys
import time

import httpx

CSV = sys.argv[1]
BASE = sys.argv[2] if len(sys.argv) > 2 else "http://localhost:8000"
ADMIN = ("admin@eduinsight.ai", "Admin@12345")
c = httpx.Client(base_url=BASE, timeout=600)


def ok(r, code=200):
    if r.status_code != code:
        raise SystemExit(f"FAIL {r.request.method} {r.request.url} -> {r.status_code}: {r.text[:500]}")
    return r.json() if "json" in r.headers.get("content-type", "") else r


tok = ok(c.post("/api/auth/login", json={"email": ADMIN[0], "password": ADMIN[1]}))["access_token"]
c.headers["Authorization"] = f"Bearer {tok}"
print("✓ admin login")

with open(CSV, "rb") as f:
    up = ok(c.post("/api/datasets/upload", files={"file": ("student_data.csv", f, "text/csv")},
                   data={"replace": "true"}), 201)
s = up["summary"]
print(f"✓ upload: {s['total_rows']} rows × {s['total_columns']} cols, valid {s['valid_rows']}, "
      f"missing cells {s['missing_total']}, dupes {s['duplicates']}, warnings {s['warnings']}")
print("  mapping:", s["column_mapping"])
ds_id = up["dataset"]["id"]
ok(c.get(f"/api/datasets/{ds_id}/preview"))
bad = c.post("/api/datasets/upload", files={"file": ("bad.csv", b"a,b\n1,2\n", "text/csv")})
assert bad.status_code == 422, bad.text
print("✓ invalid CSV rejected:", bad.json()["detail"][:90])

st = ok(c.get("/api/students", params={"page": 2, "page_size": 10, "sort_by": "final_score", "sort_dir": "desc"}))
print(f"✓ students page: total {st['total']}, pages {st['pages']}, grades {st['grades']}")
ok(c.get("/api/students", params={"search": st["items"][0]["student_id"]}))
ok(c.get("/api/students", params={"risk": "at_risk", "min_att": 50}))

runs = ok(c.post("/api/models/run-all"), 202)
t0 = time.time()
for r in runs:
    while True:
        cur = ok(c.get(f"/api/models/runs/{r['id']}"))
        if cur["status"] in ("completed", "failed"):
            break
        time.sleep(1)
    if cur["status"] == "failed":
        raise SystemExit(f"FAIL run {r['algorithm']}: {cur['error']}")
    print(f"✓ {cur['algorithm']} run #{cur['id']} completed ({time.time() - t0:.1f}s elapsed)")

cl = ok(c.get("/api/models/clustering/results"))
for a in ("kmeans", "gmm", "hierarchical"):
    m = cl[a]["metrics"]
    print(f"  {a}: silhouette={m['silhouette']:.3f} DB={m['davies_bouldin']:.3f} CH={m['calinski_harabasz']:.1f} "
          f"sizes={[p['size'] for p in m['profiles']]}")
g = cl["gmm"]["metrics"]
print(f"  gmm converged={g['converged']} iters={g['n_iter']} best BIC k="
      f"{min(g['sweep'], key=lambda x: x['bic'])['n_components']} mean conf={g['confidence']['mean']:.3f}")
pca = ok(c.get("/api/models/pca/results"))["metrics"]
print("  pca EVR:", [round(x, 3) for x in pca["explained_variance_ratio"]])
sc = ok(c.get("/api/models/pca/scatter", params={"sample": 500}))
assert len(sc["points"]) == 500
h = ok(c.get("/api/models/hmm/results"))["metrics"]
print(f"  hmm: converged={h['converged']} iters={h['n_iter']} train LL={h['training_log_likelihood']:.1f}")
for row in h["comparison"]:
    print(f"    {row['model']}: held-out LL/seq={row['heldout_loglik_per_sequence']:.4f} params={row['n_params']}")
print("    best:", h["best_heldout_model"])
print("  pi", [round(x, 3) for x in h["parameters"]["pi"]], "A", [[round(x, 3) for x in r] for r in h["parameters"]["A"]])
ok(c.get("/api/models/hmm/transition-matrix"))
seqs = ok(c.get("/api/models/hmm/sequences", params={"page_size": 5}))
dec = ok(c.post("/api/models/hmm/decode", json={"student_pk": seqs["items"][0]["id"]}))
assert dec["viterbi"]["path"] == seqs["items"][0]["states"], "decode path must match stored Viterbi path"
ok(c.post("/api/models/hmm/decode", json={"observations": ["Low", "Low", "Medium", "High", "High", "High"]}))
print("✓ HMM decode (forward/backward/viterbi) consistent with stored path")
comp = ok(c.get("/api/models/comparison"))
print("  ARI:", [(x["pair"], round(x["ari"], 3)) for x in comp["ari"]])

ov = ok(c.get("/api/analytics/overview"))
print(f"✓ overview: at-risk {ov['kpis']['at_risk']} ({ov['kpis']['at_risk_pct']:.1f}%)")
ok(c.get("/api/analytics/performance"))
ar = ok(c.get("/api/analytics/at-risk", params={"algorithm": "gmm"}))
ok(c.get("/api/analytics/at-risk/students", params={"page_size": 5}))
pid = st["items"][0]["id"]
prof = ok(c.get(f"/api/students/{pid}"))
assert prof["clusters"]["kmeans"]["cluster"] is not None and prof["hmm"]["states"]
print("✓ analytics + profile")

for rt in ["overall", "clustering", "gmm", "hierarchical", "pca", "hmm", "at_risk", "complete"]:
    for fmt in ["pdf", "csv", "xlsx"]:
        rep = ok(c.post("/api/reports/generate", json={"report_type": rt, "format": fmt}), 201)
        blob = c.get(f"/api/reports/{rep['id']}/download")
        assert blob.status_code == 200 and len(blob.content) == rep["size_bytes"]
        if rt == "complete":
            open(f"/tmp/eduinsight_{rt}.{fmt}", "wb").write(blob.content)
print("✓ 24 reports generated and downloaded")
r = c.get(f"/api/datasets/{ds_id}/download"); assert r.status_code == 200
print("✓ processed dataset download:", len(r.content), "bytes")

# role-based access
email = f"faculty{int(time.time())}@test.edu"
ok(c.post("/api/users", json={"name": "Test Faculty", "email": email, "password": "Faculty@123", "role": "faculty"}), 201)
f = httpx.Client(base_url=BASE, timeout=60)
ftok = ok(f.post("/api/auth/login", json={"email": email, "password": "Faculty@123"}))["access_token"]
f.headers["Authorization"] = f"Bearer {ftok}"
assert f.post("/api/models/kmeans/run", json={}).status_code == 403
assert f.delete(f"/api/students/{pid}").status_code == 403
assert f.get("/api/models/clustering/results").status_code == 200
assert f.post("/api/reports/generate", json={"report_type": "at_risk", "format": "csv"}).status_code == 201
ok(f.post("/api/auth/logout"))
assert f.get("/api/auth/me").status_code == 401
print("✓ faculty permissions + logout revocation")
assert httpx.get(BASE + "/api/students").status_code == 401
print("ALL CHECKS PASSED")
