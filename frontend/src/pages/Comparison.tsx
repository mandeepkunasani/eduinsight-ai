import { useQuery } from "@tanstack/react-query";
import { GitCompareArrows } from "lucide-react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, ChartTip, Empty, ErrorBox, Heatmap, isNoDataset, Legend, Loading, NoDataset, Note, PageHeader } from "../components/ui";
import { api } from "../lib/api";
import { ALGO_LABEL, fmt, fmtInt, pct, SERIES, seriesColor, stateColor } from "../lib/format";

const axis = { tickLine: false, axisLine: false } as const;

export default function Comparison() {
  const { data, isLoading, error } = useQuery({ queryKey: ["comparison"], queryFn: () => api.get<any>("/api/models/comparison") });
  if (isLoading) return <Loading />;
  if (isNoDataset(error)) return <><PageHeader title="Model Comparison" icon={GitCompareArrows} /><NoDataset /></>;
  if (error) return <ErrorBox error={error} />;
  const rows = data.clustering.filter((r: any) => r.available);
  const best = (k: string, dir: "max" | "min") => { const v = rows.map((r: any) => r[k]).filter((x: any) => x !== null); return dir === "max" ? Math.max(...v) : Math.min(...v); };
  const algos = ["kmeans", "gmm", "hierarchical"];
  const ariM = algos.map((a) => algos.map((b) => (a === b ? 1 : data.ari.find((x: any) => (x.a === a && x.b === b) || (x.a === b && x.b === a))?.ari ?? null)));
  const maxK = Math.max(0, ...rows.map((r: any) => r.sizes.length));
  const sizeData = rows.map((r: any) => ({ name: ALGO_LABEL[r.algorithm], ...Object.fromEntries(r.sizes.map((s: number, i: number) => [`C${i}`, (s / r.sizes.reduce((a: number, b: number) => a + b, 0)) * 100])) }));

  return (
    <div className="space-y-5">
      <PageHeader title="Model Comparison" icon={GitCompareArrows} sub="Latest completed run of each model on the active dataset" />
      {!rows.length ? <div className="card"><Empty title="No clustering runs yet">Run K-Means, GMM and Ward on the Clustering page to compare them.</Empty></div> : (
        <>
          <Card title="Clustering evaluation metrics" sub="Best value per metric is highlighted. Ward metrics are computed on its subsample." pad={false}>
            <div className="overflow-x-auto"><table className="tbl">
              <thead><tr><th>Model</th><th className="text-right">Run</th><th className="text-right">Clusters</th><th className="text-right">Students</th><th className="text-right">Silhouette ↑</th><th className="text-right">Davies-Bouldin ↓</th><th className="text-right">Calinski-Harabasz ↑</th><th className="text-right">Smallest cluster</th></tr></thead>
              <tbody>{data.clustering.map((r: any) => !r.available ? <tr key={r.algorithm}><td>{ALGO_LABEL[r.algorithm]}</td><td colSpan={7} className="text-slate-500">not run yet</td></tr> : (
                <tr key={r.algorithm}><td className="font-medium text-slate-100">{ALGO_LABEL[r.algorithm]}{r.stale && <> <Badge tone="amber">stale</Badge></>}</td><td className="num text-right">#{r.run_id}</td><td className="num text-right">{r.n_clusters}</td><td className="num text-right">{fmtInt(r.n_samples)}</td>
                  <Hi v={r.silhouette} best={best("silhouette", "max")} d={3} /><Hi v={r.davies_bouldin} best={best("davies_bouldin", "min")} d={3} /><Hi v={r.calinski_harabasz} best={best("calinski_harabasz", "max")} d={1} />
                  <td className="num text-right">{pct(r.min_cluster_share)}</td></tr>))}</tbody>
            </table></div>
          </Card>
          <div className="grid gap-4 xl:grid-cols-3">
            {[["silhouette", "Silhouette (higher is better)", 3], ["davies_bouldin", "Davies-Bouldin (lower is better)", 3], ["calinski_harabasz", "Calinski-Harabasz (higher is better)", 0]].map(([k, t, d]) => (
              <Card key={k as string} title={t as string}>
                <ResponsiveContainer height={200}><BarChart data={rows.map((r: any) => ({ name: ALGO_LABEL[r.algorithm], v: r[k as string] }))}><CartesianGrid vertical={false} /><XAxis dataKey="name" {...axis} /><YAxis {...axis} width={48} />
                  <Tooltip content={<ChartTip digits={d as number} />} cursor={{ fill: "rgba(255,255,255,0.03)" }} /><Bar dataKey="v" name={t as string} radius={[4, 4, 0, 0]} barSize={36}>{rows.map((_: any, i: number) => <Cell key={i} fill={SERIES[[0, 6, 2][i]]} />)}</Bar></BarChart></ResponsiveContainer>
              </Card>))}
          </div>
          <div className="grid gap-4 xl:grid-cols-2">
            <Card title="Adjusted Rand Index between models" sub="Agreement of cluster assignments on the students both models labelled (1 = identical, 0 ≈ chance)">
              <Heatmap rows={algos.map((a) => ALGO_LABEL[a])} cols={algos.map((a) => ALGO_LABEL[a])} data={ariM} digits={3} />
              <p className="mt-2 text-[11px] text-slate-500">{data.ari.map((a: any) => `${a.pair}: n = ${fmtInt(a.n_students)}`).join(" · ")}</p>
            </Card>
            <Card title="Cluster size distribution" sub="Share of students per cluster (clusters ordered by overall standing)">
              <Legend items={Array.from({ length: maxK }, (_, i) => ({ label: `Cluster ${i}`, color: seriesColor(i) }))} />
              <ResponsiveContainer height={200}><BarChart data={sizeData} layout="vertical"><CartesianGrid horizontal={false} /><XAxis type="number" {...axis} unit="%" domain={[0, 100]} /><YAxis type="category" dataKey="name" {...axis} width={70} />
                <Tooltip content={<ChartTip digits={1} />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />{Array.from({ length: maxK }, (_, i) => <Bar key={i} dataKey={`C${i}`} name={`Cluster ${i}`} stackId="s" fill={seriesColor(i)} stroke="#0f172b" strokeWidth={1} barSize={24} />)}</BarChart></ResponsiveContainer>
            </Card>
          </div>
        </>
      )}

      {data.hmm ? (
        <div className="grid gap-4 xl:grid-cols-3">
          <Card title="HMM vs baselines" sub={`Held-out log-likelihood on ${fmtInt(data.hmm.n_test)} unseen sequences (run #${data.hmm.run_id})`} pad={false} className="xl:col-span-2">
            <table className="tbl"><thead><tr><th>Model</th><th className="text-right">Free params</th><th className="text-right">Held-out LL</th><th className="text-right">LL / sequence</th><th className="text-right">Perplexity / obs.</th></tr></thead>
              <tbody>{data.hmm.comparison.map((c: any) => <tr key={c.model}><td>{c.model} {c.model === data.hmm.best_heldout_model && <Badge tone="green">highest</Badge>}</td><td className="num text-right">{c.n_params}</td><td className="num text-right">{fmt(c.heldout_loglik_total, 1)}</td><td className="num text-right">{fmt(c.heldout_loglik_per_sequence, 4)}</td><td className="num text-right">{fmt(c.perplexity_per_observation, 4)}</td></tr>)}</tbody></table>
            <div className="p-4"><Note>Baum-Welch {data.hmm.converged ? "converged" : "stopped at the iteration limit"} after {data.hmm.n_iter} iterations with {data.hmm.n_states} hidden states. The ranking above is computed from this run, not assumed.</Note></div>
          </Card>
          <Card title="Hidden-state distribution">
            <div className="space-y-2">{data.hmm.dominant_state_counts.map((d: any) => { const tot = data.hmm.dominant_state_counts.reduce((a: number, b: any) => a + b.students, 0); return (
              <div key={d.state}><div className="flex justify-between text-xs"><span className="text-slate-300">S{d.state} · {data.hmm.state_names[d.state].split(" · ")[0]}</span><span className="num">{fmtInt(d.students)}</span></div>
                <div className="mt-1 h-2 rounded-full bg-white/[0.05]"><div className="h-full rounded-full" style={{ width: `${(d.students / tot) * 100}%`, background: stateColor(d.state) }} /></div></div>); })}</div>
          </Card>
        </div>
      ) : <div className="card"><Empty title="HMM not trained yet" /></div>}
    </div>
  );
}

function Hi({ v, best, d }: { v: number | null; best: number; d: number }) {
  return <td className={`num text-right ${v === best ? "font-semibold text-emerald-300" : ""}`}>{fmt(v, d)}</td>;
}
