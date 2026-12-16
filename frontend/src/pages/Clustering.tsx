import { useQuery } from "@tanstack/react-query";
import { Boxes } from "lucide-react";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, ComposedChart, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { Dendrogram, FeatureComparison, PCAScatter, ProfilesTable, SizeChart, type Profile } from "../components/ClusterViews";
import { NumField, RunPanel, type Run } from "../components/RunPanel";
import { Badge, Card, ChartTip, Empty, ErrorBox, isNoDataset, Kpi, Legend, Loading, NoDataset, Note, PageHeader, Tabs } from "../components/ui";
import { api } from "../lib/api";
import { FEATURES, fmt, fmtInt, pct, SERIES } from "../lib/format";

type Algo = "kmeans" | "gmm" | "hierarchical" | "pca";
const axis = { tickLine: false, axisLine: false } as const;

export default function Clustering() {
  const [tab, setTab] = useState<Algo>("kmeans");
  const res = useQuery({ queryKey: ["clustering-results"], queryFn: () => api.get<Record<string, Run | null>>("/api/models/clustering/results") });
  const pca = useQuery({ queryKey: ["pca-results"], queryFn: () => api.get<Run | null>("/api/models/pca/results") });
  if (isNoDataset(res.error)) return <><PageHeader title="Clustering Analysis" icon={Boxes} /><NoDataset /></>;
  return (
    <div className="space-y-5">
      <PageHeader title="Clustering Analysis" icon={Boxes} sub="Unsupervised grouping of students on six standardised inputs (Final_Score, Total_Score and Grade excluded)"
        actions={<Tabs value={tab} onChange={setTab} tabs={[{ id: "kmeans", label: "K-Means" }, { id: "gmm", label: "Gaussian Mixture" }, { id: "hierarchical", label: "Hierarchical (Ward)" }, { id: "pca", label: "PCA" }]} />} />
      {res.error ? <ErrorBox error={res.error} /> : res.isLoading ? <Loading /> : (
        <>
          {tab === "kmeans" && <KMeansTab run={res.data!.kmeans} />}
          {tab === "gmm" && <GMMTab run={res.data!.gmm} />}
          {tab === "hierarchical" && <HierTab run={res.data!.hierarchical} />}
          {tab === "pca" && <PCATab run={pca.data ?? null} />}
        </>
      )}
    </div>
  );
}

function Metrics({ m, extra = [] }: { m: any; extra?: { label: string; value: string }[] }) {
  return (
    <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
      <Kpi label="Silhouette score" value={fmt(m.silhouette, 3)} hint={`higher is better · range −1…1${m.silhouette_sample_size < m.n_samples ? ` · sample ${fmtInt(m.silhouette_sample_size)}` : ""}`} />
      <Kpi label="Davies-Bouldin index" value={fmt(m.davies_bouldin, 3)} hint="lower is better" tone="violet" />
      <Kpi label="Calinski-Harabasz score" value={fmt(m.calinski_harabasz, 1)} hint="higher is better" tone="teal" />
      {extra.map((e) => <Kpi key={e.label} label={e.label} value={e.value} tone="amber" />)}
    </div>
  );
}

function KMeansTab({ run }: { run: Run | null }) {
  const [cfg, setCfg] = useState({ k: 5, k_min: 2, k_max: 10, n_init: 10, random_state: 42 });
  const m = run?.metrics;
  return (
    <div className="space-y-5">
      <RunPanel title="K-Means" endpoint="/api/models/kmeans/run" body={cfg} lastRun={run}>
        <NumField label="Clusters (K)" value={cfg.k} min={2} max={15} onChange={(k) => setCfg({ ...cfg, k })} />
        <NumField label="Elbow from k" value={cfg.k_min} min={2} max={15} onChange={(k_min) => setCfg({ ...cfg, k_min })} />
        <NumField label="Elbow to k" value={cfg.k_max} min={2} max={20} onChange={(k_max) => setCfg({ ...cfg, k_max })} />
        <NumField label="n_init" value={cfg.n_init} min={1} max={50} onChange={(n_init) => setCfg({ ...cfg, n_init })} />
        <NumField label="Random seed" value={cfg.random_state} onChange={(random_state) => setCfg({ ...cfg, random_state })} />
      </RunPanel>
      {!m ? <div className="card"><Empty icon={Boxes} title="K-Means has not been run">Choose K and run the model to compute clusters, the elbow curve and evaluation metrics.</Empty></div> : (
        <>
          <Metrics m={m} extra={[{ label: "Inertia (WCSS)", value: fmt(m.inertia, 0) }]} />
          <div className="grid gap-4 xl:grid-cols-2">
            <Card title="Elbow method" sub={`Inertia for k = ${m.elbow[0].k}…${m.elbow[m.elbow.length - 1].k}; chosen k = ${m.k}`}>
              <ResponsiveContainer height={260}><LineChart data={m.elbow}><CartesianGrid vertical={false} /><XAxis dataKey="k" {...axis} /><YAxis {...axis} width={56} tickFormatter={(v) => `${(v / 1000).toFixed(0)}k`} />
                <Tooltip content={<ChartTip digits={0} />} /><ReferenceLine x={m.k} stroke="#9085e9" strokeDasharray="4 3" />
                <Line dataKey="inertia" name="Inertia" stroke={SERIES[0]} strokeWidth={2} dot={{ r: 4 }} /></LineChart></ResponsiveContainer>
            </Card>
            <Card title="Silhouette score comparison" sub="Silhouette (left axis scale) for each k in the sweep">
              <ResponsiveContainer height={260}><BarChart data={m.elbow}><CartesianGrid vertical={false} /><XAxis dataKey="k" {...axis} /><YAxis {...axis} width={44} />
                <Tooltip content={<ChartTip digits={3} />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Bar dataKey="silhouette" name="Silhouette" fill={SERIES[6]} radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer>
            </Card>
          </div>
          <div className="grid gap-4 xl:grid-cols-3">
            <Card title="2D PCA cluster scatter" className="xl:col-span-2"><PCAScatter initial="kmeans" /></Card>
            <Card title="Cluster distribution" sub={`${fmtInt(m.n_samples)} students`}><SizeChart profiles={m.profiles} /></Card>
          </div>
          <Card title="Cluster feature comparison"><FeatureComparison profiles={m.profiles} /></Card>
          <Card title="Cluster profiles" sub="Raw-unit feature means per cluster; clusters numbered from lowest (0) to highest overall standing" pad={false}><ProfilesTable profiles={m.profiles} risk={m.at_risk_crosstab} /></Card>
        </>
      )}
    </div>
  );
}

function GMMTab({ run }: { run: Run | null }) {
  const [cfg, setCfg] = useState({ n_components: 5, sweep_min: 1, sweep_max: 10, covariance_type: "full", n_init: 3, max_iter: 200, random_state: 42 });
  const m = run?.metrics;
  const best = m ? m.sweep.reduce((a: any, b: any) => (b.bic < a.bic ? b : a)) : null;
  return (
    <div className="space-y-5">
      <RunPanel title="GMM" endpoint="/api/models/gmm/run" body={cfg} lastRun={run}>
        <NumField label="Components" value={cfg.n_components} min={1} max={15} onChange={(n_components) => setCfg({ ...cfg, n_components })} />
        <NumField label="BIC sweep from" value={cfg.sweep_min} min={1} max={15} onChange={(sweep_min) => setCfg({ ...cfg, sweep_min })} />
        <NumField label="BIC sweep to" value={cfg.sweep_max} min={1} max={20} onChange={(sweep_max) => setCfg({ ...cfg, sweep_max })} />
        <label className="w-32"><span className="label">Covariance</span><select className="input" value={cfg.covariance_type} onChange={(e) => setCfg({ ...cfg, covariance_type: e.target.value })}>{["full", "tied", "diag", "spherical"].map((c) => <option key={c}>{c}</option>)}</select></label>
        <NumField label="n_init" value={cfg.n_init} min={1} max={20} onChange={(n_init) => setCfg({ ...cfg, n_init })} />
        <NumField label="Max EM iter" value={cfg.max_iter} min={10} max={2000} onChange={(max_iter) => setCfg({ ...cfg, max_iter })} />
      </RunPanel>
      {!m ? <div className="card"><Empty icon={Boxes} title="GMM has not been run">Fit a Gaussian Mixture Model with Expectation-Maximisation to get soft (probabilistic) memberships.</Empty></div> : (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <Kpi label="EM convergence" value={m.converged ? "Converged" : "Not converged"} hint={`${m.n_iter} iterations · lower bound ${fmt(m.lower_bound, 3)}`} tone={m.converged ? "teal" : "red"} />
            <Kpi label="Silhouette (hard labels)" value={fmt(m.silhouette, 3)} hint="higher is better" />
            <Kpi label="Mean membership confidence" value={pct(m.confidence.mean)} hint={`${pct(m.confidence.share_above_0_9)} of students ≥ 0.9`} tone="violet" />
            <Kpi label="BIC / AIC" value={fmt(m.bic, 0)} hint={`AIC ${fmt(m.aic, 0)} · lowest BIC at ${best.n_components} components`} tone="amber" />
          </div>
          <div className="grid gap-4 xl:grid-cols-2">
            <Card title="BIC and AIC versus component count" sub="Lower is better; BIC penalises extra parameters more strongly">
              <Legend items={[{ label: "BIC", color: SERIES[0] }, { label: "AIC", color: SERIES[1] }]} />
              <ResponsiveContainer height={250}><LineChart data={m.sweep}><CartesianGrid vertical={false} /><XAxis dataKey="n_components" {...axis} /><YAxis {...axis} width={64} domain={["auto", "auto"]} tickFormatter={(v) => `${(v / 1000).toFixed(1)}k`} />
                <Tooltip content={<ChartTip digits={0} />} /><ReferenceLine x={m.n_components} stroke="#9085e9" strokeDasharray="4 3" />
                <Line dataKey="bic" name="BIC" stroke={SERIES[0]} strokeWidth={2} dot={{ r: 4 }} /><Line dataKey="aic" name="AIC" stroke={SERIES[1]} strokeWidth={2} dot={{ r: 4 }} /></LineChart></ResponsiveContainer>
            </Card>
            <Card title="Posterior probability visualisation" sub="Distribution of each student's highest membership probability (confidence)">
              <ResponsiveContainer height={270}><BarChart data={m.confidence.histogram} barCategoryGap={2}><CartesianGrid vertical={false} /><XAxis dataKey="bin" {...axis} tick={{ fontSize: 10 }} /><YAxis {...axis} width={44} />
                <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} /><Bar dataKey="count" name="Students" fill={SERIES[2]} radius={[4, 4, 0, 0]} /></BarChart></ResponsiveContainer>
              <p className="text-[11px] text-slate-500">{pct(m.confidence.share_below_0_6)} of students have confidence below 0.6 — their membership is genuinely ambiguous.</p>
            </Card>
          </div>
          <div className="grid gap-4 xl:grid-cols-3">
            <Card title="PCA-based component visualisation" className="xl:col-span-2"><PCAScatter initial="gmm" /></Card>
            <Card title="Component distribution" sub="Hard assignment = most likely component"><SizeChart profiles={m.profiles} unit="Component" />
              <div className="mt-2 space-y-1 text-xs text-slate-400">{m.weights.map((w: number, i: number) => <div key={i} className="flex justify-between"><span>Mixing weight π{i}</span><span className="num">{w.toFixed(3)}</span></div>)}</div></Card>
          </div>
          <Card title="Component feature comparison"><FeatureComparison profiles={m.profiles} unit="Component" /></Card>
          <Card title="Component profiles" pad={false}><ProfilesTable profiles={m.profiles} risk={m.at_risk_crosstab} unit="Component" /></Card>
        </>
      )}
    </div>
  );
}

function HierTab({ run }: { run: Run | null }) {
  const [cfg, setCfg] = useState({ n_clusters: 5, sample_size: 3000, random_state: 42 });
  const m = run?.metrics;
  const cmp = useQuery({ queryKey: ["comparison"], queryFn: () => api.get<any>("/api/models/comparison"), enabled: !!m });
  return (
    <div className="space-y-5">
      <RunPanel title="Hierarchical" endpoint="/api/models/hierarchical/run" body={cfg} lastRun={run}>
        <NumField label="Clusters" value={cfg.n_clusters} min={2} max={15} onChange={(n_clusters) => setCfg({ ...cfg, n_clusters })} />
        <NumField label="Sample size" value={cfg.sample_size} min={100} max={10000} step={100} onChange={(sample_size) => setCfg({ ...cfg, sample_size })} w="w-32" />
        <NumField label="Random seed" value={cfg.random_state} onChange={(random_state) => setCfg({ ...cfg, random_state })} />
        <div className="pb-2 text-xs text-slate-400">Linkage <Badge tone="violet">Ward</Badge> · Distance <Badge tone="violet">Euclidean</Badge></div>
      </RunPanel>
      {!m ? <div className="card"><Empty icon={Boxes} title="Hierarchical clustering has not been run">Ward linkage is O(n²) in memory, so it runs on a random subsample (default 3,000 students).</Empty></div> : (
        <>
          <Note>Fitted on a random subsample of {fmtInt(m.sample_size)} of {fmtInt(m.population_size)} students. Metrics, sizes and profiles describe the subsample; students outside it have no Ward label.</Note>
          <Metrics m={m} extra={[{ label: "Dendrogram cut height", value: fmt(m.cut_height, 2) }]} />
          <Card title="Dendrogram" sub="Last 30 merges (leaf labels: sample index, or (n) = number of students merged below). Dashed line = cut into the chosen number of clusters.">
            <Dendrogram d={m.dendrogram} cut={m.cut_height} />
          </Card>
          <div className="grid gap-4 xl:grid-cols-3">
            <Card title="Cluster distribution"><SizeChart profiles={m.profiles} /></Card>
            <Card title="Ward vs K-Means and GMM" sub="Adjusted Rand Index on students labelled by both models" className="xl:col-span-2">
              {cmp.data ? (
                <table className="tbl"><thead><tr><th>Pair</th><th className="text-right">Students compared</th><th className="text-right">ARI</th><th>Interpretation</th></tr></thead>
                  <tbody>{cmp.data.ari.filter((a: any) => a.pair.includes("hierarchical")).map((a: any) => (
                    <tr key={a.pair}><td>{a.pair.replace("hierarchical", "Ward")}</td><td className="num text-right">{fmtInt(a.n_students)}</td><td className="num text-right">{fmt(a.ari, 3)}</td>
                      <td className="text-xs text-slate-400">{a.ari === null ? "other model not run" : a.ari > 0.65 ? "strong agreement" : a.ari > 0.3 ? "moderate agreement" : a.ari > 0.1 ? "weak agreement" : "near chance"}</td></tr>))}</tbody></table>
              ) : <Loading />}
              <p className="mt-2 text-[11px] text-slate-500">ARI = 1 means identical partitions; ≈ 0 means agreement no better than chance. It is invariant to how clusters are numbered.</p>
            </Card>
          </div>
          <Card title="Cluster feature comparison"><FeatureComparison profiles={m.profiles} /></Card>
          <Card title="Cluster profiles" pad={false}><ProfilesTable profiles={m.profiles as Profile[]} risk={m.at_risk_crosstab} /></Card>
        </>
      )}
    </div>
  );
}

function PCATab({ run }: { run: Run | null }) {
  const m = run?.metrics;
  const scree = m ? m.explained_variance_ratio.map((v: number, i: number) => ({ pc: `PC${i + 1}`, explained: v * 100, cumulative: m.cumulative_variance_ratio[i] * 100 })) : [];
  return (
    <div className="space-y-5">
      <RunPanel title="PCA" endpoint="/api/models/pca/run" body={{ random_state: 42 }} lastRun={run}>
        <p className="pb-2 text-sm text-slate-400">Principal Component Analysis on the six standardised features (all six components retained).</p>
      </RunPanel>
      {!m ? <div className="card"><Empty icon={Boxes} title="PCA has not been run">Run PCA to see explained variance and the 2-D projection used by every scatter plot.</Empty></div> : (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <Kpi label="PC1 explained variance" value={pct(m.explained_variance_ratio[0])} />
            <Kpi label="PC2 explained variance" value={pct(m.explained_variance_ratio[1])} tone="violet" />
            <Kpi label="PC1 + PC2 cumulative" value={pct(m.cumulative_variance_ratio[1])} tone="teal" hint="share of structure visible in 2-D plots" />
            <Kpi label="Components for 80%" value={m.components_for_80pct} tone="amber" />
          </div>
          <div className="grid gap-4 xl:grid-cols-2">
            <Card title="Scree plot" sub="Bars: explained variance per component · line: cumulative">
              <Legend items={[{ label: "Explained %", color: SERIES[0] }, { label: "Cumulative %", color: SERIES[6] }]} />
              <ResponsiveContainer height={260}><ComposedChart data={scree}><CartesianGrid vertical={false} /><XAxis dataKey="pc" {...axis} /><YAxis {...axis} width={40} unit="%" domain={[0, 100]} />
                <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />
                <Bar dataKey="explained" name="Explained %" fill={SERIES[0]} radius={[4, 4, 0, 0]} /><Line dataKey="cumulative" name="Cumulative %" stroke={SERIES[6]} strokeWidth={2} dot={{ r: 4 }} /></ComposedChart></ResponsiveContainer>
            </Card>
            <Card title="Component loadings" sub="Weight of each standardised feature in PC1–PC3" pad={false}>
              <table className="tbl"><thead><tr><th>Feature</th>{["PC1", "PC2", "PC3"].map((p) => <th key={p} className="text-right">{p}</th>)}</tr></thead>
                <tbody>{m.loadings.map((l: any) => <tr key={l.feature}><td>{FEATURES.find((f) => f.key === l.feature)?.label}</td>{["PC1", "PC2", "PC3"].map((p) => <td key={p} className="num text-right" style={{ color: Math.abs(l[p]) > 0.4 ? "#c4b5fd" : undefined }}>{l[p].toFixed(3)}</td>)}</tr>)}</tbody></table>
            </Card>
          </div>
          <Card title="2D projection" sub="Colour by any model to explore cluster separation"><PCAScatter initial="kmeans" /></Card>
        </>
      )}
    </div>
  );
}
