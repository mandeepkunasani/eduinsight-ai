import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis } from "recharts";
import { api } from "../lib/api";
import { FEATURES, fmt, fmtInt, pct, RISK, SAFE, seriesColor, stateColor } from "../lib/format";
import { ChartTip, Empty, ErrorBox, Legend, Loading, Tabs } from "./ui";

export interface Profile { cluster: number; size: number; share: number; feature_means: Record<string, number>; feature_z: Record<string, number>; mean_z: number; description: string }
const axis = { tickLine: false, axisLine: false } as const;

export function ProfilesTable({ profiles, risk, unit = "Cluster" }: { profiles: Profile[]; risk?: { cluster: number; at_risk_rate: number | null; mean_final_score: number | null }[] | null; unit?: string }) {
  return (
    <div className="overflow-x-auto"><table className="tbl">
      <thead><tr><th>{unit}</th><th className="text-right">Students</th><th className="text-right">Share</th>{FEATURES.map((f) => <th key={f.key} className="text-right">{f.short}</th>)}
        {risk && <><th className="text-right">Mean Final*</th><th className="text-right">At-risk*</th></>}<th>Profile (vs dataset mean)</th></tr></thead>
      <tbody>{profiles.map((p) => { const r = risk?.find((x) => x.cluster === p.cluster); return (
        <tr key={p.cluster}>
          <td><span className="inline-flex items-center gap-2 font-medium text-slate-100"><span className="h-2.5 w-2.5 rounded-full" style={{ background: seriesColor(p.cluster) }} />{unit} {p.cluster}</span></td>
          <td className="num text-right">{fmtInt(p.size)}</td><td className="num text-right">{pct(p.share)}</td>
          {FEATURES.map((f) => <td key={f.key} className="num text-right" title={`z = ${p.feature_z[f.key].toFixed(2)}`}
            style={{ color: p.feature_z[f.key] > 0.25 ? "#93c5fd" : p.feature_z[f.key] < -0.25 ? "#fca5a5" : undefined }}>{fmt(p.feature_means[f.key])}</td>)}
          {risk && <><td className="num text-right">{fmt(r?.mean_final_score)}</td><td className="num text-right">{pct(r?.at_risk_rate)}</td></>}
          <td className="whitespace-normal text-xs text-slate-400">{p.description}</td>
        </tr>); })}</tbody>
    </table>
      {risk && <p className="px-3 pt-2 text-[11px] text-slate-500">* Post-hoc: Final_Score was not a model input. Blue/red feature values are ≥0.25 SD above/below the dataset mean.</p>}
    </div>
  );
}

export function SizeChart({ profiles, unit = "Cluster" }: { profiles: Profile[]; unit?: string }) {
  const d = profiles.map((p) => ({ name: `${unit[0]}${p.cluster}`, Students: p.size, c: p.cluster }));
  return (
    <ResponsiveContainer height={240}>
      <BarChart data={d}><CartesianGrid vertical={false} /><XAxis dataKey="name" {...axis} /><YAxis {...axis} width={44} />
        <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
        <Bar dataKey="Students" radius={[4, 4, 0, 0]}>{d.map((x) => <Cell key={x.c} fill={seriesColor(x.c)} />)}</Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

/** Grouped bars: standardised mean of each feature per cluster. */
export function FeatureComparison({ profiles, unit = "Cluster" }: { profiles: Profile[]; unit?: string }) {
  const data = FEATURES.map((f) => ({ feature: f.short, ...Object.fromEntries(profiles.map((p) => [`${unit} ${p.cluster}`, p.feature_z[f.key]])) }));
  return (
    <>
      <Legend items={profiles.map((p) => ({ label: `${unit} ${p.cluster}`, color: seriesColor(p.cluster) }))} />
      <ResponsiveContainer height={270}>
        <BarChart data={data} barGap={2}><CartesianGrid vertical={false} /><XAxis dataKey="feature" {...axis} /><YAxis {...axis} width={36} />
          <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
          {profiles.map((p) => <Bar key={p.cluster} dataKey={`${unit} ${p.cluster}`} fill={seriesColor(p.cluster)} radius={[3, 3, 0, 0]} />)}
        </BarChart>
      </ResponsiveContainer>
      <p className="text-[11px] text-slate-500">Values are z-scores (0 = dataset average, ±1 = one standard deviation).</p>
    </>
  );
}

interface ScatterPt { id: number; student_id: string; pc1: number; pc2: number; kmeans: number | null; gmm: number | null; hierarchical: number | null; hmm_state: number | null; at_risk: boolean | null }
type ColorBy = "kmeans" | "gmm" | "hierarchical" | "hmm_state" | "at_risk";

export function PCAScatter({ initial = "kmeans", lock = false }: { initial?: ColorBy; lock?: boolean }) {
  const [by, setBy] = useState<ColorBy>(initial);
  const { data, isLoading, error } = useQuery({ queryKey: ["pca-scatter"], queryFn: () => api.get<{ points: ScatterPt[]; explained: number[]; n_total: number }>("/api/models/pca/scatter", { sample: 2500 }), retry: false });
  if (isLoading) return <Loading />;
  if (error) return /PCA has not been run/.test((error as Error).message) ? <Empty title="PCA not run yet">Run PCA (PCA tab) to project students onto two principal components.</Empty> : <ErrorBox error={error} />;
  if (!data) return null;
  const groups = new Map<string, { color: string; pts: ScatterPt[] }>();
  for (const p of data.points) {
    const v = p[by];
    const key = v === null || v === undefined ? "Unassigned" : by === "at_risk" ? (v ? "At risk" : "Not at risk") : by === "hmm_state" ? `State ${v}` : `Cluster ${v}`;
    const color = v === null || v === undefined ? "#475569" : by === "at_risk" ? (v ? RISK : SAFE) : by === "hmm_state" ? stateColor(v as number) : seriesColor(v as number);
    if (!groups.has(key)) groups.set(key, { color, pts: [] });
    groups.get(key)!.pts.push(p);
  }
  const entries = [...groups.entries()].sort(([a], [b]) => (a === "Unassigned" ? -1 : b === "Unassigned" ? 1 : a.localeCompare(b, undefined, { numeric: true })));
  return (
    <div>
      {!lock && <div className="mb-3"><Tabs value={by} onChange={setBy} tabs={[{ id: "kmeans", label: "K-Means" }, { id: "gmm", label: "GMM" }, { id: "hierarchical", label: "Ward" }, { id: "hmm_state", label: "HMM state" }, { id: "at_risk", label: "At-risk label" }]} /></div>}
      <Legend items={entries.map(([k, v]) => ({ label: `${k} (${v.pts.length})`, color: v.color }))} />
      <ResponsiveContainer height={380}>
        <ScatterChart margin={{ top: 10, right: 10 }}>
          <CartesianGrid /><XAxis type="number" dataKey="pc1" name="PC1" {...axis} tickFormatter={(v) => v.toFixed(0)} label={{ value: `PC1 (${(data.explained[0] * 100).toFixed(1)}% variance)`, position: "insideBottom", offset: -2, fill: "#64748b", fontSize: 11 }} />
          <YAxis type="number" dataKey="pc2" name="PC2" {...axis} width={40} tickFormatter={(v) => v.toFixed(0)} label={{ value: `PC2 (${(data.explained[1] * 100).toFixed(1)}%)`, angle: -90, position: "insideLeft", fill: "#64748b", fontSize: 11 }} />
          <ZAxis range={[14, 14]} />
          <Tooltip content={({ active, payload }) => active && payload?.[0] ? (() => { const p = payload[0].payload as ScatterPt; return (
            <div className="rounded-xl border border-white/10 bg-navy-900/95 px-3 py-2 text-xs"><p className="font-medium text-white">{p.student_id}</p>
              <p className="text-slate-400">K-Means {p.kmeans ?? "—"} · GMM {p.gmm ?? "—"} · Ward {p.hierarchical ?? "—"} · HMM S{p.hmm_state ?? "—"}</p>
              <p className="num text-slate-400">PC1 {p.pc1.toFixed(2)}, PC2 {p.pc2.toFixed(2)}</p></div>); })() : null} />
          {entries.map(([k, v]) => <Scatter key={k} name={k} data={v.pts} fill={v.color} fillOpacity={k === "Unassigned" ? 0.25 : 0.7} isAnimationActive={false} />)}
        </ScatterChart>
      </ResponsiveContainer>
      <p className="text-[11px] text-slate-500">Random sample of {data.points.length.toLocaleString()} of {data.n_total.toLocaleString()} students projected with the stored PCA components. Ward labels exist only for the students in its subsample.</p>
    </div>
  );
}

/** Dendrogram drawn from scipy's (icoord, dcoord) output. */
export function Dendrogram({ d, cut }: { d: { icoord: number[][]; dcoord: number[][]; ivl: string[]; color_list: string[] }; cut: number }) {
  const W = 900, H = 320, padL = 44, padB = 50, padT = 10;
  const maxX = d.ivl.length * 10;
  const maxY = Math.max(...d.dcoord.flat(), cut) * 1.05;
  const x = (v: number) => padL + (v / maxX) * (W - padL - 10);
  const y = (v: number) => padT + (1 - v / maxY) * (H - padT - padB);
  // branches below the cut (one colour) vs above it; scipy colour order does not match our cluster ids, so no per-cluster colours here
  const colorOf = (c: string) => (c === "C0" ? "#64748b" : "#9085e9");
  const ticks = Array.from({ length: 5 }, (_, i) => (maxY / 4) * i);
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Dendrogram">
      {ticks.map((t) => <g key={t}><line x1={padL} x2={W - 10} y1={y(t)} y2={y(t)} stroke="rgba(148,163,184,0.08)" /><text x={padL - 6} y={y(t) + 3} textAnchor="end" fontSize="10" fill="#64748b">{t.toFixed(0)}</text></g>)}
      {d.icoord.map((xs, i) => <polyline key={i} fill="none" strokeWidth={1.6} stroke={colorOf(d.color_list[i])} points={xs.map((xx, j) => `${x(xx)},${y(d.dcoord[i][j])}`).join(" ")} />)}
      <line x1={padL} x2={W - 10} y1={y(cut)} y2={y(cut)} stroke="#e66767" strokeDasharray="5 4" />
      <text x={W - 12} y={y(cut) - 5} textAnchor="end" fontSize="10" fill="#fca5a5">cut = {cut.toFixed(1)}</text>
      {d.ivl.map((l, i) => <text key={i} transform={`translate(${x(i * 10 + 5)},${H - padB + 10}) rotate(60)`} fontSize="9" fill="#64748b">{l}</text>)}
      <text x={12} y={H / 2} transform={`rotate(-90 12 ${H / 2})`} fontSize="10" fill="#64748b" textAnchor="middle">Ward merge distance</text>
    </svg>
  );
}
