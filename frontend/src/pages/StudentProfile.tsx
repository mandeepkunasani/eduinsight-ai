import { useQuery } from "@tanstack/react-query";
import { ArrowLeft, Mail, UserRound } from "lucide-react";
import { Link, useParams } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Badge, Card, ChartTip, Empty, ErrorBox, Legend, Loading, Note } from "../components/ui";
import { api } from "../lib/api";
import { ALGO_LABEL, FEATURES, fmt, pct, RISK, SERIES, seriesColor } from "../lib/format";
import { ObsChip, StateChip } from "./HMM";

const axis = { tickLine: false, axisLine: false } as const;

export default function StudentProfile() {
  const { id } = useParams();
  const { data: s, isLoading, error } = useQuery({ queryKey: ["student", id], queryFn: () => api.get<any>(`/api/students/${id}`) });
  if (isLoading) return <Loading />;
  if (error) return <ErrorBox error={error} />;
  if (!s) return null;

  // Each axis is shown as a share of its scale (0–100, or 0–10 for features averaging ≤ 10) so mixed scales stay comparable.
  const radar = FEATURES.map((f) => {
    const avg = s.dataset_averages[f.key];
    const scale = avg !== null && avg <= 10 ? 10 : 100;
    return { feature: f.short, Student: s[f.key] === null ? 0 : (s[f.key] / scale) * 100, "Dataset average": avg === null ? 0 : (avg / scale) * 100, rawS: s[f.key], rawA: avg, scale };
  });
  const name = [s.first_name, s.last_name].filter(Boolean).join(" ") || s.student_id;

  return (
    <div className="space-y-5">
      <Link to="/students" className="inline-flex items-center gap-1 text-sm text-slate-400 hover:text-white"><ArrowLeft className="h-4 w-4" />Student database</Link>
      <div className="card card-pad flex flex-wrap items-center gap-5">
        <div className="grid h-16 w-16 place-items-center rounded-2xl bg-gradient-to-br from-blue-500 to-violet-600 text-xl font-semibold text-white">{name.split(" ").map((p: string) => p[0]).slice(0, 2).join("")}</div>
        <div className="mr-auto">
          <h1 className="text-2xl font-semibold text-white">{name}</h1>
          <p className="mt-1 flex flex-wrap items-center gap-3 text-sm text-slate-400"><span className="num">{s.student_id}</span>{s.email && <span className="flex items-center gap-1"><Mail className="h-3.5 w-3.5" />{s.email}</span>}<span>Row {s.row_number} in CSV</span></p>
          <div className="mt-2 flex flex-wrap gap-1.5">{Object.entries(s.extra || {}).slice(0, 10).map(([k, v]) => <Badge key={k}>{k.replace(/_/g, " ")}: {v === null ? "—" : String(v)}</Badge>)}</div>
        </div>
        <div className="grid grid-cols-3 gap-3 text-center">
          <Stat label="Final_Score" value={fmt(s.final_score)} />
          <Stat label="Total_Score" value={fmt(s.total_score)} />
          <Stat label="Grade" value={s.grade ?? "—"} />
        </div>
        <div>{s.at_risk === null ? <Badge>No Final_Score</Badge> : s.at_risk ? <span className="badge bg-red-500/15 px-3 py-1.5 text-sm text-red-300">At risk · Final &lt; 50</span> : <span className="badge bg-blue-500/15 px-3 py-1.5 text-sm text-blue-300">Not at risk</span>}</div>
      </div>

      <Note>“Cluster membership describes similarity to other students. It is not a guaranteed performance prediction.” The at-risk status comes only from the Final_Score rule; models never saw Final_Score.</Note>

      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Performance radar" sub="Six model inputs vs dataset average (as % of each scale)">
          <Legend items={[{ label: "Student", color: SERIES[0] }, { label: "Dataset average", color: "#94a3b8" }]} />
          <ResponsiveContainer height={300}>
            <RadarChart data={radar} outerRadius="72%">
              <PolarGrid stroke="rgba(148,163,184,0.15)" /><PolarAngleAxis dataKey="feature" tick={{ fill: "#94a3b8", fontSize: 11 }} /><PolarRadiusAxis domain={[0, 100]} tick={false} axisLine={false} />
              <Radar name="Dataset average" dataKey="Dataset average" stroke="#94a3b8" fill="#94a3b8" fillOpacity={0.12} strokeDasharray="4 3" />
              <Radar name="Student" dataKey="Student" stroke={SERIES[0]} fill={SERIES[0]} fillOpacity={0.3} strokeWidth={2} />
              <Tooltip content={({ active, payload }) => active && payload?.[0] ? (() => { const p = payload[0].payload; return <div className="rounded-xl border border-white/10 bg-navy-900/95 px-3 py-2 text-xs"><p className="font-medium text-white">{p.feature} (0–{p.scale})</p><p className="text-slate-300">Student: <span className="num">{fmt(p.rawS)}</span></p><p className="text-slate-400">Average: <span className="num">{fmt(p.rawA)}</span></p></div>; })() : null} />
            </RadarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Assessment scores" sub="Raw value, dataset average and percentile rank" pad={false} className="xl:col-span-2">
          <table className="tbl"><thead><tr><th>Input feature</th><th className="text-right">Student</th><th className="text-right">Dataset avg</th><th className="text-right">Difference</th><th className="w-1/3">Percentile</th></tr></thead>
            <tbody>{FEATURES.map((f) => { const v = s[f.key], a = s.dataset_averages[f.key], p = s.percentiles[f.key]; return (
              <tr key={f.key}><td className="text-slate-100">{f.label}</td><td className="num text-right font-medium text-white">{v === null ? <Badge tone="amber">missing</Badge> : fmt(v)}</td><td className="num text-right">{fmt(a)}</td>
                <td className="num text-right" style={{ color: v === null ? undefined : v >= a ? "#93c5fd" : "#fca5a5" }}>{v === null ? "—" : `${v - a >= 0 ? "+" : ""}${fmt(v - a)}`}</td>
                <td>{p === null ? "—" : <div className="flex items-center gap-2"><div className="h-2 flex-1 rounded-full bg-white/[0.05]"><div className="h-full rounded-full bg-gradient-to-r from-blue-500 to-violet-500" style={{ width: `${p}%` }} /></div><span className="num w-10 text-right text-xs">{p.toFixed(0)}</span></div>}</td></tr>); })}</tbody></table>
        </Card>
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        {(["kmeans", "gmm", "hierarchical"] as const).map((a) => { const c = s.clusters[a]; return (
          <Card key={a} title={`${ALGO_LABEL[a]} assignment`} sub={c.run_id ? `Run #${c.run_id}${c.stale ? " · records edited since run" : ""}` : "Model not run"}>
            {!c.run_id ? <p className="text-sm text-slate-500">Run {ALGO_LABEL[a]} on the Clustering page.</p>
              : c.cluster === null ? <p className="text-sm text-slate-400">This student was not in the Ward subsample, so no hierarchical label exists.</p>
              : <div><div className="flex items-center gap-3"><span className="grid h-12 w-12 place-items-center rounded-xl text-lg font-semibold text-white" style={{ background: seriesColor(c.cluster) }}>{c.cluster}</span>
                <div><p className="font-medium text-white">{a === "gmm" ? "Component" : "Cluster"} {c.cluster}</p><p className="text-xs text-slate-400">{c.profile ? `${c.profile.size.toLocaleString()} students · ${pct(c.profile.share)}` : ""}</p></div></div>
                {c.profile && <p className="mt-3 text-sm text-slate-300">{c.profile.description}</p>}</div>}
          </Card>); })}
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="GMM membership probabilities" sub="Posterior P(component | student) from EM">
          {s.gmm_probabilities.length ? (
            <ResponsiveContainer height={220}><BarChart data={s.gmm_probabilities.map((g: any) => ({ name: `C${g.component}`, p: g.probability, c: g.component }))}><CartesianGrid vertical={false} /><XAxis dataKey="name" {...axis} /><YAxis {...axis} width={36} domain={[0, 1]} />
              <Tooltip content={<ChartTip digits={4} />} cursor={{ fill: "rgba(255,255,255,0.03)" }} /><Bar dataKey="p" name="Probability" radius={[4, 4, 0, 0]}>{s.gmm_probabilities.map((g: any) => <Cell key={g.component} fill={seriesColor(g.component)} />)}</Bar></BarChart></ResponsiveContainer>
          ) : <Empty title="GMM not run yet" />}
        </Card>
        <Card title="HMM hidden-state progression" sub={s.hmm ? `Run #${s.hmm.run_id} · ${s.hmm.split === "test" ? "held-out sequence" : "training sequence"}` : "HMM not trained"}>
          {s.hmm?.states ? (
            <div>
              <div className="grid grid-cols-6 gap-2">{s.hmm.stages.map((st: string, i: number) => (
                <div key={st} className="flex flex-col items-center gap-1.5 rounded-xl border border-white/[0.06] bg-white/[0.02] p-2">
                  <span className="text-[10px] text-slate-500">{i + 1}. {st}</span><ObsChip o={s.hmm.observations[i]} /><span className="text-slate-600">↓</span><StateChip s={s.hmm.states[i]} />
                </div>))}</div>
              <div className="mt-3 flex flex-wrap items-center gap-3 text-sm text-slate-300">Dominant state <StateChip s={s.hmm.dominant_state} /> <span className="text-xs text-slate-400">{s.hmm.state_names[s.hmm.dominant_state]}</span>
                <span className="ml-auto num text-xs text-slate-500">log P(O) = {fmt(s.hmm.log_likelihood, 3)}</span></div>
            </div>
          ) : <Empty title="No HMM results" />}
        </Card>
      </div>
      {s.at_risk && <p className="text-xs" style={{ color: RISK }}>Flagged by the rule Final_Score &lt; 50 (score {fmt(s.final_score)}).</p>}
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] px-4 py-2"><p className="text-[11px] text-slate-400">{label}</p><p className="num text-lg font-semibold text-white">{value}</p></div>;
}

export function ProfilePlaceholder() {
  return <Empty icon={UserRound} title="Select a student" />;
}
