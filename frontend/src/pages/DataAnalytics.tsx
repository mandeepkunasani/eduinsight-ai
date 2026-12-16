import { useQuery } from "@tanstack/react-query";
import { BarChart3 } from "lucide-react";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { Card, ChartTip, ErrorBox, Heatmap, isNoDataset, Loading, NoDataset, Note, PageHeader } from "../components/ui";
import { api } from "../lib/api";
import { FEATURES, fmt, fmtInt, pct, RISK, SAFE, SERIES } from "../lib/format";

interface Perf {
  stats: { key: string; label: string; count: number; missing: number; mean: number; std: number; min: number; q1: number; median: number; q3: number; max: number }[];
  histograms: Record<string, { bin: string; count: number }[]>;
  correlation: { labels: string[]; matrix: (number | null)[][] };
  categorical: Record<string, { value: string; students: number; mean_final_score: number | null; at_risk_rate: number | null }[]>;
  scatter_sample: { midterm_score: number; final_score: number; attendance: number }[];
}
const axis = { tickLine: false, axisLine: false } as const;

export default function DataAnalytics() {
  const { data, isLoading, error } = useQuery({ queryKey: ["performance"], queryFn: () => api.get<Perf>("/api/analytics/performance") });
  const [feat, setFeat] = useState("attendance");
  const [cat, setCat] = useState<string | null>(null);
  if (isLoading) return <Loading />;
  if (isNoDataset(error)) return <><PageHeader title="Data Analytics" icon={BarChart3} /><NoDataset /></>;
  if (error || !data) return <ErrorBox error={error} />;
  const cats = Object.keys(data.categorical);
  const catKey = cat ?? cats[0];
  const opts = [...FEATURES.map((f) => ({ key: f.key, label: f.label })), { key: "final_score", label: "Final_Score" }];

  return (
    <div className="space-y-6">
      <PageHeader title="Data Analytics" icon={BarChart3} sub="Descriptive statistics, distributions and associations in the active dataset" />
      <Card title="Descriptive statistics" sub="Computed over non-missing values" pad={false}>
        <div className="overflow-x-auto"><table className="tbl">
          <thead><tr><th>Measure</th>{["N", "Missing", "Mean", "Std", "Min", "Q1", "Median", "Q3", "Max"].map((h) => <th key={h} className="text-right">{h}</th>)}</tr></thead>
          <tbody>{data.stats.map((s) => (
            <tr key={s.key}><td className="font-medium text-slate-100">{s.label}</td><td className="num text-right">{fmtInt(s.count)}</td><td className="num text-right">{fmtInt(s.missing)}</td>
              {[s.mean, s.std, s.min, s.q1, s.median, s.q3, s.max].map((v, i) => <td key={i} className="num text-right">{fmt(v, 2)}</td>)}</tr>))}</tbody>
        </table></div>
      </Card>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Distribution" sub="Histogram of the selected measure"
          actions={<select className="input w-52" value={feat} onChange={(e) => setFeat(e.target.value)}>{opts.map((o) => <option key={o.key} value={o.key}>{o.label}</option>)}</select>}>
          <ResponsiveContainer height={280}>
            <BarChart data={data.histograms[feat]} barCategoryGap={2}>
              <CartesianGrid vertical={false} /><XAxis dataKey="bin" {...axis} /><YAxis {...axis} width={44} />
              <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
              <Bar dataKey="count" name="Students" fill={SERIES[0]} radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </Card>
        <Card title="Midterm vs Final_Score" sub={`Random sample of ${data.scatter_sample.length} students · red = Final < 50`}>
          <ResponsiveContainer height={280}>
            <ScatterChart margin={{ right: 10 }}>
              <CartesianGrid /><XAxis type="number" dataKey="midterm_score" name="Midterm" {...axis} domain={[0, 100]} />
              <YAxis type="number" dataKey="final_score" name="Final" {...axis} width={36} domain={[0, 100]} /><ZAxis range={[18, 18]} />
              <Tooltip content={<ChartTip />} />
              <Scatter name="Not at risk" data={data.scatter_sample.filter((d) => d.final_score >= 50)} fill={SAFE} fillOpacity={0.55} />
              <Scatter name="At risk" data={data.scatter_sample.filter((d) => d.final_score < 50)} fill={RISK} fillOpacity={0.75} />
            </ScatterChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card title="Correlation matrix" sub="Pearson correlation between numeric columns (orange = negative, blue = positive)">
        <Heatmap rows={data.correlation.labels} cols={data.correlation.labels} data={data.correlation.matrix} digits={2} diverging />
        <div className="mt-3"><Note>Correlation with Final_Score is shown for interpretation only. Final_Score, Total_Score and Grade are never used as clustering or HMM inputs.</Note></div>
      </Card>

      {cats.length > 0 && (
        <Card title="Breakdown by categorical attribute" sub="Additional dataset columns (not model inputs)"
          actions={<select className="input w-56" value={catKey} onChange={(e) => setCat(e.target.value)}>{cats.map((c) => <option key={c}>{c}</option>)}</select>}>
          <div className="grid gap-4 lg:grid-cols-2">
            <ResponsiveContainer height={260}>
              <BarChart data={data.categorical[catKey].map((r) => ({ ...r, rate: (r.at_risk_rate ?? 0) * 100 }))}>
                <CartesianGrid vertical={false} /><XAxis dataKey="value" {...axis} /><YAxis {...axis} width={36} unit="%" />
                <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Bar dataKey="rate" name="At-risk rate %" fill={RISK} radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
            <table className="tbl"><thead><tr><th>{catKey}</th><th className="text-right">Students</th><th className="text-right">Mean Final</th><th className="text-right">At-risk rate</th></tr></thead>
              <tbody>{data.categorical[catKey].map((r) => <tr key={r.value}><td>{r.value}</td><td className="num text-right">{fmtInt(r.students)}</td><td className="num text-right">{fmt(r.mean_final_score)}</td><td className="num text-right">{pct(r.at_risk_rate)}</td></tr>)}</tbody></table>
          </div>
        </Card>
      )}
    </div>
  );
}
