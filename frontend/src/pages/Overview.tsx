import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, BookCheck, CalendarCheck, ClipboardList, FolderKanban, GraduationCap, LayoutDashboard, PenLine, Users } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Card, ChartTip, Empty, ErrorBox, isNoDataset, Kpi, Legend, Loading, NoDataset, PageHeader, Tabs } from "../components/ui";
import { api } from "../lib/api";
import { ALGO_LABEL, dt, fmt, fmtInt, RISK, SAFE, seriesColor, SERIES, stateColor } from "../lib/format";

export interface Overview {
  dataset: { id: number; name: string; rows: number; upload_date: string };
  kpis: Record<string, number | null>;
  at_risk_rule: string;
  final_score_distribution: { bin: string; count: number }[];
  attendance_distribution: { bin: string; count: number }[];
  grade_distribution: { grade: string; count: number }[];
  risk_split: { label: string; count: number }[];
  assessment_averages: { feature: string; mean: number; median: number }[];
  stage_trend: { stage: string; all: number; at_risk: number | null; not_at_risk: number | null }[];
  cluster_distribution: Record<string, { label: number; count: number; share: number }[]>;
  hmm_state_distribution: { label: number; count: number; share: number; name: string | null }[];
  model_runs: Record<string, number | null>;
}

const axis = { tickLine: false, axisLine: false } as const;

export default function OverviewPage() {
  const { data, isLoading, error } = useQuery({ queryKey: ["overview"], queryFn: () => api.get<Overview>("/api/analytics/overview") });
  const [algo, setAlgo] = useState<"kmeans" | "gmm" | "hierarchical">("kmeans");
  if (isLoading) return <Loading />;
  if (isNoDataset(error)) return <><PageHeader title="Overview" icon={LayoutDashboard} /><NoDataset /></>;
  if (error || !data) return <ErrorBox error={error} />;
  const k = data.kpis;
  const clusterData = data.cluster_distribution[algo];

  return (
    <div className="space-y-6">
      <PageHeader title="Overview Dashboard" icon={LayoutDashboard}
        sub={<>Live from <span className="text-slate-200">{data.dataset.name}</span> · uploaded {dt(data.dataset.upload_date)} · at-risk rule: <span className="font-mono text-slate-200">{data.at_risk_rule}</span></>} />

      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Kpi label="Total Students" value={fmtInt(k.total_students)} icon={Users} />
        <Kpi label="Average Attendance" value={`${fmt(k.avg_attendance)}%`} icon={CalendarCheck} tone="teal" />
        <Kpi label="Average Assignment Score" value={fmt(k.avg_assignments_avg)} icon={ClipboardList} tone="violet" />
        <Kpi label="Average Quiz Score" value={fmt(k.avg_quizzes_avg)} icon={PenLine} tone="violet" />
        <Kpi label="Average Midterm Score" value={fmt(k.avg_midterm_score)} icon={BookCheck} />
        <Kpi label="Average Project Score" value={fmt(k.avg_projects_score)} icon={FolderKanban} tone="teal" />
        <Kpi label="Students At Risk" value={fmtInt(k.at_risk)} icon={AlertTriangle} tone="red" hint={`of ${fmtInt(k.students_with_final_score)} with a Final_Score`} />
        <Kpi label="At-Risk Percentage" value={`${fmt(k.at_risk_pct)}%`} icon={GraduationCap} tone="amber" hint={data.at_risk_rule} />
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Student performance distribution" sub="Final_Score, 10-point bins · red bins fall under the at-risk threshold" className="xl:col-span-2">
          <ResponsiveContainer height={260}>
            <BarChart data={data.final_score_distribution} barCategoryGap={2}>
              <CartesianGrid vertical={false} /><XAxis dataKey="bin" {...axis} /><YAxis {...axis} width={40} />
              <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
              <Bar dataKey="count" name="Students" radius={[4, 4, 0, 0]}>
                {data.final_score_distribution.map((b) => <Cell key={b.bin} fill={parseInt(b.bin) < 50 ? RISK : SAFE} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="At-risk vs not at risk" sub="Rule-based label from Final_Score (post-hoc only)">
          <div className="space-y-4 pt-2">
            {data.risk_split.map((r) => {
              const total = data.risk_split.reduce((s, x) => s + x.count, 0) || 1;
              const color = r.label === "At risk" ? RISK : r.label === "Not at risk" ? SAFE : "#64748b";
              return (
                <div key={r.label}>
                  <div className="mb-1 flex justify-between text-sm"><span className="text-slate-300">{r.label}</span><span className="num text-slate-200">{fmtInt(r.count)} · {fmt((r.count / total) * 100)}%</span></div>
                  <div className="h-3 overflow-hidden rounded-full bg-white/[0.05]"><div className="h-full rounded-full" style={{ width: `${(r.count / total) * 100}%`, background: color }} /></div>
                </div>
              );
            })}
            <Link to="/at-risk" className="btn-ghost w-full">Open at-risk analysis</Link>
          </div>
        </Card>
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card title="Attendance distribution" sub="Attendance (%), 5-point bins">
          <ResponsiveContainer height={220}>
            <BarChart data={data.attendance_distribution.filter((d) => d.count > 0 || parseInt(d.bin) >= 40)} barCategoryGap={2}>
              <CartesianGrid vertical={false} /><XAxis dataKey="bin" {...axis} interval={1} /><YAxis {...axis} width={40} />
              <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
              <Bar dataKey="count" name="Students" fill={SERIES[2]} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Grade distribution" sub="Grade column from the dataset">
          <ResponsiveContainer height={220}>
            <BarChart data={data.grade_distribution}>
              <CartesianGrid vertical={false} /><XAxis dataKey="grade" {...axis} /><YAxis {...axis} width={40} />
              <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
              <Bar dataKey="count" name="Students" fill={SERIES[6]} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Assessment-wise average performance" sub="Mean of each model input (raw units)">
          <ResponsiveContainer height={220}>
            <BarChart data={data.assessment_averages} layout="vertical" margin={{ left: 10 }}>
              <CartesianGrid horizontal={false} /><XAxis type="number" {...axis} /><YAxis type="category" dataKey="feature" {...axis} width={86} />
              <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
              <Bar dataKey="mean" name="Mean" fill={SERIES[0]} radius={[0, 4, 4, 0]} barSize={14} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Performance across assessment stages" sub="Mean score per stage in the assumed order used by the HMM; stages use their own units" className="xl:col-span-1">
          <Legend items={[{ label: "At risk", color: RISK }, { label: "Not at risk", color: SAFE }, { label: "All students", color: "#94a3b8" }]} />
          <ResponsiveContainer height={230}>
            <LineChart data={data.stage_trend} margin={{ top: 10, right: 10 }}>
              <CartesianGrid vertical={false} /><XAxis dataKey="stage" {...axis} tick={{ fontSize: 10 }} /><YAxis {...axis} width={36} />
              <Tooltip content={<ChartTip />} />
              <Line dataKey="at_risk" name="At risk" stroke={RISK} strokeWidth={2} dot={{ r: 4 }} />
              <Line dataKey="not_at_risk" name="Not at risk" stroke={SAFE} strokeWidth={2} dot={{ r: 4 }} />
              <Line dataKey="all" name="All students" stroke="#94a3b8" strokeWidth={2} strokeDasharray="4 3" dot={{ r: 4 }} />
            </LineChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Cluster distribution" sub={data.model_runs[algo] ? `Latest ${ALGO_LABEL[algo]} run #${data.model_runs[algo]}` : "Not run yet"}
          actions={<Tabs value={algo} onChange={setAlgo} tabs={[{ id: "kmeans", label: "K-Means" }, { id: "gmm", label: "GMM" }, { id: "hierarchical", label: "Ward" }]} />}>
          {clusterData.length ? (
            <ResponsiveContainer height={240}>
              <BarChart data={clusterData.map((d) => ({ ...d, name: `Cluster ${d.label}` }))}>
                <CartesianGrid vertical={false} /><XAxis dataKey="name" {...axis} /><YAxis {...axis} width={40} />
                <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Bar dataKey="count" name="Students" radius={[4, 4, 0, 0]}>{clusterData.map((d) => <Cell key={d.label} fill={seriesColor(d.label)} />)}</Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : <Empty title="No clustering results" action={<Link to="/clustering" className="btn-ghost">Go to Clustering</Link>} />}
        </Card>
        <Card title="HMM hidden-state distribution" sub={data.model_runs.hmm ? `Dominant Viterbi state per student · run #${data.model_runs.hmm}` : "Not trained yet"}>
          {data.hmm_state_distribution.length ? (
            <ResponsiveContainer height={240}>
              <BarChart data={data.hmm_state_distribution.map((d) => ({ ...d, name: `S${d.label}` }))}>
                <CartesianGrid vertical={false} /><XAxis dataKey="name" {...axis} /><YAxis {...axis} width={40} />
                <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Bar dataKey="count" name="Students" radius={[4, 4, 0, 0]}>{data.hmm_state_distribution.map((d) => <Cell key={d.label} fill={stateColor(d.label)} />)}</Bar>
              </BarChart>
            </ResponsiveContainer>
          ) : <Empty title="No HMM results" action={<Link to="/hmm" className="btn-ghost">Go to HMM Analysis</Link>} />}
        </Card>
      </div>
    </div>
  );
}
