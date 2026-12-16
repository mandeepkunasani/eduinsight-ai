import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { AlertTriangle, ShieldCheck, Users } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, ChartTip, ClusterChip, Empty, ErrorBox, isNoDataset, Kpi, Legend, Loading, NoDataset, Note, PageHeader, Pagination, Tabs } from "../components/ui";
import { api } from "../lib/api";
import { FEATURES, fmt, fmtInt, pct, RISK, SAFE, seriesColor, stateColor } from "../lib/format";
import { StateChip } from "./HMM";

const axis = { tickLine: false, axisLine: false } as const;
type Algo = "kmeans" | "gmm" | "hierarchical";

export default function AtRisk() {
  const [algo, setAlgo] = useState<Algo>("kmeans");
  const sum = useQuery({ queryKey: ["at-risk", algo], queryFn: () => api.get<any>("/api/analytics/at-risk", { algorithm: algo }), placeholderData: keepPreviousData });
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [status, setStatus] = useState<"at_risk" | "not_at_risk" | "all">("at_risk");
  const [sort, setSort] = useState("final_score");
  const nav = useNavigate();
  const list = useQuery({ queryKey: ["at-risk-list", page, search, status, sort], queryFn: () => api.get<any>("/api/analytics/at-risk/students", { page, page_size: 20, search, status, sort_by: sort }), placeholderData: keepPreviousData });

  if (isNoDataset(sum.error)) return <><PageHeader title="At-Risk Analysis" icon={AlertTriangle} /><NoDataset /></>;
  if (sum.error) return <ErrorBox error={sum.error} />;
  if (!sum.data) return <Loading />;
  const d = sum.data;
  if (!d.available) return <div className="card"><Empty icon={AlertTriangle} title="Final_Score not available">The at-risk rule needs a Final_Score column in the dataset.</Empty></div>;
  const unit = algo === "gmm" ? "Component" : "Cluster";

  return (
    <div className="space-y-5">
      <PageHeader title="At-Risk Student Analysis" icon={AlertTriangle} sub={<>Monitoring view based on the rule <span className="font-mono text-slate-200">{d.rule}</span></>} />
      <Note tone="warn">
        <b>Analytical monitoring tool — not a validated prediction system.</b> “At risk” is a fixed rule applied to Final_Score. Cluster membership and HMM hidden states are unsupervised descriptions learned <i>without</i> Final_Score; the at-risk rates shown for them are post-hoc associations, not predictions.
      </Note>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Kpi label="Students at risk" value={fmtInt(d.at_risk)} icon={AlertTriangle} tone="red" />
        <Kpi label="At-risk percentage" value={`${fmt(d.at_risk_pct)}%`} tone="amber" hint={`of ${fmtInt(d.with_final_score)} with a Final_Score`} />
        <Kpi label="Not at risk" value={fmtInt(d.not_at_risk)} icon={ShieldCheck} tone="blue" />
        <Kpi label="Total students" value={fmtInt(d.total)} icon={Users} tone="violet" />
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title={`At-risk distribution by ${unit.toLowerCase()}`} sub={d.cluster_run_id ? `Latest run #${d.cluster_run_id}${d.cluster_stale ? " · records edited since" : ""}` : "Model not run yet"}
          actions={<Tabs value={algo} onChange={(v) => setAlgo(v)} tabs={[{ id: "kmeans", label: "K-Means" }, { id: "gmm", label: "GMM" }, { id: "hierarchical", label: "Ward" }]} />}>
          {d.by_cluster.length ? <RiskBars rows={d.by_cluster} label={(g) => `${unit[0]}${g}`} color={seriesColor} /> : <Empty title="No results for this model" />}
        </Card>
        <Card title="At-risk distribution by HMM hidden state" sub="Students grouped by dominant Viterbi state">
          {d.by_hmm_state.length ? <RiskBars rows={d.by_hmm_state} label={(g) => `S${g}`} color={stateColor} names={d.hmm_state_names} /> : <Empty title="HMM not trained yet" />}
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Attendance and assessment profile" sub="Mean of each model input by at-risk label">
          <Legend items={[{ label: "At risk", color: RISK }, { label: "Not at risk", color: SAFE }]} />
          <ResponsiveContainer height={250}><BarChart data={d.profile} barGap={2}><CartesianGrid vertical={false} /><XAxis dataKey="feature" {...axis} /><YAxis {...axis} width={36} />
            <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} /><Bar dataKey="at_risk" name="At risk" fill={RISK} radius={[3, 3, 0, 0]} /><Bar dataKey="not_at_risk" name="Not at risk" fill={SAFE} radius={[3, 3, 0, 0]} /></BarChart></ResponsiveContainer>
        </Card>
        <Card title="Final_Score distribution" sub="5-point bins; red bins are below 50">
          <ResponsiveContainer height={270}><BarChart data={d.final_score_histogram} barCategoryGap={1}><CartesianGrid vertical={false} /><XAxis dataKey="bin" {...axis} interval={1} tick={{ fontSize: 10 }} /><YAxis {...axis} width={40} />
            <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} /><Bar dataKey="count" name="Students" radius={[3, 3, 0, 0]}>{d.final_score_histogram.map((b: any) => <Cell key={b.bin} fill={parseInt(b.bin) < 50 ? RISK : SAFE} />)}</Bar></BarChart></ResponsiveContainer>
        </Card>
      </div>

      <div className="card overflow-hidden">
        <div className="flex flex-wrap items-center gap-3 p-4">
          <h3 className="card-title mr-auto">Student table</h3>
          <input className="input max-w-xs" placeholder="Search ID or name" value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }} />
          <select className="input w-44" value={status} onChange={(e) => { setStatus(e.target.value as any); setPage(1); }}><option value="at_risk">At risk only</option><option value="not_at_risk">Not at risk</option><option value="all">All</option></select>
          <select className="input w-44" value={sort} onChange={(e) => setSort(e.target.value)}><option value="final_score">Sort: Final_Score</option><option value="attendance">Sort: Attendance</option><option value="midterm_score">Sort: Midterm</option><option value="student_id">Sort: Student ID</option></select>
        </div>
        {list.error ? <ErrorBox error={list.error} /> : !list.data ? <Loading /> : (
          <>
            <div className="overflow-x-auto"><table className="tbl">
              <thead><tr><th>Student ID</th><th>Name</th>{FEATURES.map((f) => <th key={f.key} className="text-right">{f.short}</th>)}<th className="text-right">Final</th><th>K-Means</th><th>GMM</th><th>HMM path</th><th>Status</th></tr></thead>
              <tbody>{list.data.items.map((s: any) => (
                <tr key={s.id} className="cursor-pointer" onClick={() => nav(`/students/${s.id}`)}>
                  <td className="num text-slate-400">{s.student_id}</td><td className="text-slate-100">{s.name ?? "—"}</td>
                  {FEATURES.map((f) => <td key={f.key} className="num text-right">{fmt(s[f.key])}</td>)}
                  <td className="num text-right font-semibold" style={{ color: s.at_risk ? "#fca5a5" : undefined }}>{fmt(s.final_score)}</td>
                  <td><ClusterChip id={s.kmeans_cluster} color={seriesColor(s.kmeans_cluster ?? 0)} /></td>
                  <td><ClusterChip id={s.gmm_component} color={seriesColor(s.gmm_component ?? 0)} /></td>
                  <td>{s.hmm_path ? <div className="flex gap-0.5">{s.hmm_path.split("").map((c: string, i: number) => <StateChip key={i} s={+c} small />)}</div> : "—"}</td>
                  <td>{s.at_risk ? <Badge tone="red">At risk</Badge> : <Badge tone="blue">Not at risk</Badge>}</td>
                </tr>))}</tbody>
            </table></div>
            <Pagination page={list.data.page} pages={list.data.pages} total={list.data.total} onPage={setPage} />
          </>
        )}
      </div>
    </div>
  );
}

function RiskBars({ rows, label, color, names }: { rows: any[]; label: (g: number) => string; color: (i: number) => string; names?: string[] }) {
  return (
    <div className="space-y-3">
      {rows.map((r) => (
        <div key={r.group}>
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="flex items-center gap-2 text-slate-300"><span className="h-2.5 w-2.5 rounded-full" style={{ background: color(r.group) }} />{label(r.group)}{names?.[r.group] && <span className="text-slate-500">· {names[r.group].split(" · ")[0]}</span>}</span>
            <span className="num text-slate-400">{fmtInt(r.at_risk)} / {fmtInt(r.students)} · <span className="text-slate-100">{pct(r.at_risk_rate)}</span></span>
          </div>
          <div className="flex h-3 overflow-hidden rounded-full bg-white/[0.05]">
            <div style={{ width: `${r.at_risk_rate * 100}%`, background: RISK }} />
          </div>
        </div>
      ))}
      <p className="pt-1 text-[11px] text-slate-500">Bar length = share of the group with Final_Score &lt; 50.</p>
    </div>
  );
}
