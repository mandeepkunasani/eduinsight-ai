import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Workflow } from "lucide-react";
import { useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { NumField, RunPanel, type Run } from "../components/RunPanel";
import { Badge, Card, ChartTip, Empty, ErrorBox, Heatmap, isNoDataset, Kpi, Legend, Loading, NoDataset, Note, PageHeader, Pagination, Tabs } from "../components/ui";
import { api } from "../lib/api";
import { fmt, fmtInt, pct, SERIES, stateColor, SYMBOL_COLOR } from "../lib/format";

const axis = { tickLine: false, axisLine: false } as const;
const SYM = ["Low", "Medium", "High"] as const;

export function StateChip({ s, small = false }: { s: number; small?: boolean }) {
  return <span className={`num inline-grid place-items-center rounded-md font-semibold text-white ${small ? "h-5 w-6 text-[10px]" : "h-6 w-8 text-xs"}`} style={{ background: stateColor(s) }}>S{s}</span>;
}
export function ObsChip({ o }: { o: string }) {
  return <span className="inline-grid h-6 w-8 place-items-center rounded-md text-[10px] font-semibold" style={{ background: SYMBOL_COLOR[o] + "33", color: SYMBOL_COLOR[o] }} title={o}>{o[0]}</span>;
}

export default function HMMPage() {
  const res = useQuery({ queryKey: ["hmm-results"], queryFn: () => api.get<Run | null>("/api/models/hmm/results") });
  const [cfg, setCfg] = useState({ n_states: 2, max_iter: 200, n_restarts: 5, tol: 0.0001, test_fraction: 0.2, random_state: 42 });
  const [tab, setTab] = useState<"model" | "sequences" | "decoder" | "comparison">("model");
  if (isNoDataset(res.error)) return <><PageHeader title="HMM Analysis" icon={Workflow} /><NoDataset /></>;
  if (res.error) return <ErrorBox error={res.error} />;
  const run = res.data ?? null;
  const m = run?.metrics;

  return (
    <div className="space-y-5">
      <PageHeader title="Hidden Markov Model Analysis" icon={Workflow}
        sub="Categorical HMM over an assumed six-stage assessment sequence · Forward, Backward, Baum-Welch and Viterbi implemented from scratch in NumPy"
        actions={m && <Tabs value={tab} onChange={setTab} tabs={[{ id: "model", label: "Trained model" }, { id: "sequences", label: "Viterbi sequences" }, { id: "decoder", label: "Forward-Backward explorer" }, { id: "comparison", label: "Baseline comparison" }]} />} />
      <RunPanel title="HMM training" endpoint="/api/models/hmm/train" body={cfg} lastRun={run}>
        <NumField label="Hidden states" value={cfg.n_states} min={2} max={8} onChange={(n_states) => setCfg({ ...cfg, n_states })} />
        <NumField label="Max iterations" value={cfg.max_iter} min={5} max={2000} onChange={(max_iter) => setCfg({ ...cfg, max_iter })} />
        <NumField label="Random restarts" value={cfg.n_restarts} min={1} max={50} onChange={(n_restarts) => setCfg({ ...cfg, n_restarts })} />
        <NumField label="Tolerance (ΔLL/seq)" value={cfg.tol} step={0.00001} min={0} onChange={(tol) => setCfg({ ...cfg, tol })} w="w-36" />
        <NumField label="Held-out fraction" value={cfg.test_fraction} step={0.05} min={0.05} max={0.5} onChange={(test_fraction) => setCfg({ ...cfg, test_fraction })} w="w-32" />
        <NumField label="Seed" value={cfg.random_state} onChange={(random_state) => setCfg({ ...cfg, random_state })} w="w-24" />
      </RunPanel>
      <Note tone="warn">Stage order <b>Attendance → Assignments → Quizzes → Midterm → Projects → Participation</b> is assumed: the dataset has no timestamps. Each score is mapped to Low / Medium / High using tertiles of the training split, which discards detail within each band.</Note>
      {res.isLoading ? <Loading /> : !m ? <div className="card"><Empty icon={Workflow} title="No HMM trained yet">Train the model to estimate π, A and B with Baum-Welch and decode every student with Viterbi.</Empty></div> : (
        <>
          {tab === "model" && <ModelTab m={m} />}
          {tab === "sequences" && <SequencesTab names={m.parameters.state_names} />}
          {tab === "decoder" && <DecoderTab />}
          {tab === "comparison" && <ComparisonTab m={m} />}
        </>
      )}
    </div>
  );
}

function ModelTab({ m }: { m: any }) {
  const p = m.parameters;
  const S = p.state_names.map((_: string, i: number) => `S${i}`);
  const hist = m.history.map((v: number, i: number) => ({ iter: i, ll: v }));
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Kpi label="Baum-Welch convergence" value={m.converged ? "Converged" : "Max iterations"} hint={`${m.n_iter} EM iterations (best restart)`} tone={m.converged ? "teal" : "amber"} />
        <Kpi label="Training log-likelihood" value={fmt(m.training_log_likelihood, 1)} hint={`${fmt(m.training_log_likelihood_per_sequence, 4)} per sequence · ${fmtInt(m.n_train)} sequences`} />
        <Kpi label="Hidden states" value={m.n_states} hint="ordered by expected emission level" tone="violet" />
        <Kpi label="Best held-out model" value={<span className="text-base">{m.best_heldout_model}</span>} hint={`${fmtInt(m.n_test)} held-out sequences`} tone="amber" />
      </div>
      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Convergence graph" sub="Total training log-likelihood per Baum-Welch iteration (non-decreasing by EM)" className="xl:col-span-2">
          <ResponsiveContainer height={250}><LineChart data={hist}><CartesianGrid vertical={false} /><XAxis dataKey="iter" {...axis} /><YAxis {...axis} width={70} domain={["auto", "auto"]} tickFormatter={(v) => v.toFixed(0)} />
            <Tooltip content={<ChartTip digits={2} labelFmt={(l: number) => `Iteration ${l}`} />} /><Line dataKey="ll" name="Log-likelihood" stroke={SERIES[0]} strokeWidth={2} dot={false} /></LineChart></ResponsiveContainer>
        </Card>
        <Card title="Random restarts" sub="Best final log-likelihood is kept" pad={false}>
          <table className="tbl"><thead><tr><th>#</th><th className="text-right">Log-lik.</th><th className="text-right">Iter.</th><th>Conv.</th></tr></thead>
            <tbody>{m.restarts.map((r: any) => { const best = Math.max(...m.restarts.map((x: any) => x.log_likelihood)); return (
              <tr key={r.restart}><td>{r.restart}{r.log_likelihood === best && <Badge tone="green">best</Badge>}</td><td className="num text-right">{fmt(r.log_likelihood, 2)}</td><td className="num text-right">{r.iterations}</td><td>{r.converged ? "✓" : "—"}</td></tr>); })}</tbody></table>
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Initial state probabilities π">
          <div className="space-y-3">{p.pi.map((v: number, i: number) => (
            <div key={i}><div className="mb-1 flex items-center justify-between text-sm"><span className="flex items-center gap-2"><StateChip s={i} small /><span className="text-xs text-slate-400">{p.state_names[i]}</span></span><span className="num">{v.toFixed(4)}</span></div>
              <div className="h-2 rounded-full bg-white/[0.05]"><div className="h-full rounded-full" style={{ width: `${v * 100}%`, background: stateColor(i) }} /></div></div>))}</div>
        </Card>
        <Card title="Transition probability matrix A" sub="Row = state at stage t, column = state at t+1"><Heatmap rows={S} cols={S} data={p.A} digits={4} /></Card>
        <Card title="Emission probability matrix B" sub="P(observation | hidden state)"><Heatmap rows={S} cols={p.symbols} data={p.B} hue="violet" digits={4} /></Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-3">
        <Card title="Hidden-state distribution" sub="Students by dominant (most frequent) Viterbi state">
          <ResponsiveContainer height={230}><BarChart data={m.dominant_state_counts.map((d: any) => ({ ...d, name: `S${d.state}` }))}><CartesianGrid vertical={false} /><XAxis dataKey="name" {...axis} /><YAxis {...axis} width={44} />
            <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} /><Bar dataKey="students" name="Students" radius={[4, 4, 0, 0]}>{m.dominant_state_counts.map((d: any) => <Cell key={d.state} fill={stateColor(d.state)} />)}</Bar></BarChart></ResponsiveContainer>
        </Card>
        <Card title="State occupancy by assessment stage" sub="Viterbi-decoded state counts at each stage" className="xl:col-span-2">
          <Legend items={S.map((s: string, i: number) => ({ label: `${s} · ${p.state_names[i].split(" · ")[0]}`, color: stateColor(i) }))} />
          <ResponsiveContainer height={230}><BarChart data={m.state_occupancy_viterbi}><CartesianGrid vertical={false} /><XAxis dataKey="stage" {...axis} /><YAxis {...axis} width={44} />
            <Tooltip content={<ChartTip />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />{S.map((s: string, i: number) => <Bar key={s} dataKey={s} stackId="a" fill={stateColor(i)} stroke="#0f172b" strokeWidth={1} />)}</BarChart></ResponsiveContainer>
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="State-wise Low / Medium / High distribution" sub="Share of observations assigned to each state by Viterbi">
          <Legend items={SYM.map((s) => ({ label: s, color: SYMBOL_COLOR[s] }))} />
          <ResponsiveContainer height={220}><BarChart data={m.viterbi_symbol_distribution.map((d: any) => ({ ...d, name: `S${d.state}`, Low: d.Low * 100, Medium: d.Medium * 100, High: d.High * 100 }))} layout="vertical">
            <CartesianGrid horizontal={false} /><XAxis type="number" {...axis} unit="%" domain={[0, 100]} /><YAxis type="category" dataKey="name" {...axis} width={30} />
            <Tooltip content={<ChartTip digits={1} />} cursor={{ fill: "rgba(255,255,255,0.03)" }} />{SYM.map((s) => <Bar key={s} dataKey={s} stackId="a" fill={SYMBOL_COLOR[s]} stroke="#0f172b" strokeWidth={1} barSize={26} />)}</BarChart></ResponsiveContainer>
        </Card>
        <Card title="Tertile cut-points" sub="Computed on the training split; applied to every student" pad={false}>
          <table className="tbl"><thead><tr><th>Stage</th><th className="text-right">Low if ≤</th><th className="text-right">Medium if ≤</th><th className="text-right">High if &gt;</th></tr></thead>
            <tbody>{Object.entries(p.cutpoints).map(([k, v]: any) => <tr key={k}><td>{k}</td><td className="num text-right">{fmt(v.low_max, 2)}</td><td className="num text-right">{fmt(v.medium_max, 2)}</td><td className="num text-right">{fmt(v.medium_max, 2)}</td></tr>)}</tbody></table>
        </Card>
      </div>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Most common Viterbi paths" pad={false}>
          <table className="tbl"><thead><tr><th>Path ({p.stages.join(" → ")})</th><th className="text-right">Students</th></tr></thead>
            <tbody>{m.top_viterbi_paths.map((t: any) => <tr key={t.path}><td><div className="flex gap-1">{t.path.split("").map((c: string, i: number) => <StateChip key={i} s={+c} small />)}</div></td><td className="num text-right">{fmtInt(t.students)}</td></tr>)}</tbody></table>
        </Card>
        {m.at_risk_crosstab && (
          <Card title="Post-hoc at-risk rate by dominant state" sub="Final_Score was not used to train the HMM" pad={false}>
            <table className="tbl"><thead><tr><th>State</th><th className="text-right">Students</th><th className="text-right">At risk</th><th className="text-right">Rate</th><th className="text-right">Mean Final</th></tr></thead>
              <tbody>{m.at_risk_crosstab.map((r: any) => <tr key={r.state}><td><StateChip s={r.state} small /></td><td className="num text-right">{fmtInt(r.students)}</td><td className="num text-right">{fmtInt(r.at_risk)}</td><td className="num text-right">{pct(r.at_risk_rate)}</td><td className="num text-right">{fmt(r.mean_final_score)}</td></tr>)}</tbody></table>
          </Card>
        )}
      </div>
    </div>
  );
}

function SequencesTab({ names }: { names: string[] }) {
  const [page, setPage] = useState(1);
  const [search, setSearch] = useState("");
  const [state, setState] = useState("");
  const { data, isLoading, error } = useQuery({
    queryKey: ["hmm-seqs", page, search, state],
    queryFn: () => api.get<any>("/api/models/hmm/sequences", { page, page_size: 20, search, state }), placeholderData: keepPreviousData,
  });
  return (
    <div className="card overflow-hidden">
      <div className="flex flex-wrap gap-3 p-4">
        <input className="input max-w-xs" placeholder="Search student ID or name" value={search} onChange={(e) => { setSearch(e.target.value); setPage(1); }} />
        <select className="input max-w-xs" value={state} onChange={(e) => { setState(e.target.value); setPage(1); }}><option value="">All dominant states</option>{names.map((n, i) => <option key={i} value={i}>S{i} · {n.split(" · ")[0]}</option>)}</select>
      </div>
      {error ? <ErrorBox error={error} /> : isLoading || !data ? <Loading /> : (
        <>
          <div className="overflow-x-auto"><table className="tbl">
            <thead><tr><th>Student</th><th>Observations ({data.stages.join(" → ")})</th><th>Viterbi state path</th><th>Dominant</th><th className="text-right">log P(O)</th><th>Split</th><th className="text-right">Final*</th></tr></thead>
            <tbody>{data.items.map((r: any) => (
              <tr key={r.id}><td><span className="num text-slate-400">{r.student_id}</span> <span className="text-slate-200">{r.name}</span></td>
                <td><div className="flex gap-1">{r.observations.map((o: string, i: number) => <ObsChip key={i} o={o} />)}</div></td>
                <td><div className="flex gap-1">{r.states.map((s: number, i: number) => <StateChip key={i} s={s} />)}</div></td>
                <td><StateChip s={r.dominant_state} /></td><td className="num text-right">{fmt(r.log_likelihood, 3)}</td>
                <td><Badge tone={r.split === "test" ? "amber" : "slate"}>{r.split}</Badge></td><td className="num text-right">{fmt(r.final_score)}</td></tr>))}</tbody>
          </table></div>
          <Pagination page={data.page} pages={data.pages} total={data.total} onPage={setPage} />
          <p className="px-4 pb-3 text-[11px] text-slate-500">* Final_Score shown for interpretation only. "test" rows were held out from Baum-Welch training.</p>
        </>
      )}
    </div>
  );
}

function DecoderTab() {
  const [mode, setMode] = useState<"student" | "custom">("custom");
  const [obs, setObs] = useState<string[]>(["Low", "Low", "Medium", "Medium", "High", "High"]);
  const [sid, setSid] = useState("");
  const [result, setResult] = useState<any>(null);
  const [err, setErr] = useState<unknown>(null);
  const lookup = useQuery({ queryKey: ["decode-lookup", sid], queryFn: () => api.get<any>("/api/students", { search: sid, page_size: 6 }), enabled: mode === "student" && sid.length >= 2 });
  const run = async (body: any) => { setErr(null); try { setResult(await api.post("/api/models/hmm/decode", body)); } catch (e) { setErr(e); } };
  const names: string[] = result?.state_names ?? [];
  const N = names.length;
  return (
    <div className="space-y-5">
      <Card title="Decode a sequence" sub="Runs the scaled Forward algorithm, the Backward algorithm, posterior smoothing and Viterbi on one sequence with the trained parameters">
        <div className="mb-4"><Tabs value={mode} onChange={setMode} tabs={[{ id: "custom", label: "Custom sequence" }, { id: "student", label: "Existing student" }]} /></div>
        {mode === "custom" ? (
          <div className="flex flex-wrap items-end gap-3">
            {["Attendance", "Assignments", "Quizzes", "Midterm", "Projects", "Participation"].map((st, i) => (
              <label key={st} className="w-32"><span className="label">{st}</span><select className="input" value={obs[i]} onChange={(e) => setObs(obs.map((o, j) => (j === i ? e.target.value : o)))}>{SYM.map((s) => <option key={s}>{s}</option>)}</select></label>))}
            <button className="btn-primary" onClick={() => run({ observations: obs })}>Run algorithms</button>
          </div>
        ) : (
          <div className="max-w-md">
            <input className="input" placeholder="Type a Student ID or name" value={sid} onChange={(e) => setSid(e.target.value)} />
            <div className="mt-2 space-y-1">{lookup.data?.items.map((s: any) => (
              <button key={s.id} className="flex w-full justify-between rounded-lg px-3 py-1.5 text-left text-sm hover:bg-white/[0.05]" onClick={() => run({ student_pk: s.id })}>
                <span><span className="num text-slate-400">{s.student_id}</span> {[s.first_name, s.last_name].filter(Boolean).join(" ")}</span><span className="text-xs text-blue-300">decode →</span></button>))}</div>
          </div>
        )}
        {err ? <div className="mt-3"><ErrorBox error={err} /></div> : null}
      </Card>
      {result && (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
            <Kpi label="log P(O | λ) — Forward" value={fmt(result.forward.log_likelihood, 4)} hint={`P(O) = ${result.forward.likelihood.toExponential(3)}`} />
            <Kpi label="Best path log-probability — Viterbi" value={fmt(result.viterbi.log_prob, 4)} hint={`P(path, O) = ${result.viterbi.prob.toExponential(3)}`} tone="violet" />
            <Kpi label="Share of P(O) on best path" value={pct(result.viterbi.prob / result.forward.likelihood)} tone="teal" />
            <Kpi label="Student" value={<span className="text-base">{result.student?.student_id ?? "custom"}</span>} hint={result.student ? `Final_Score ${fmt(result.student.final_score)}` : undefined} tone="amber" />
          </div>
          <Card title="Step-by-step" pad={false}>
            <div className="overflow-x-auto"><table className="tbl">
              <thead><tr><th>Stage t</th><th>Observation</th>{Array.from({ length: N }, (_, i) => <th key={"a" + i} className="text-right">α̂ₜ(S{i})</th>)}<th className="text-right">cₜ</th>
                {Array.from({ length: N }, (_, i) => <th key={"b" + i} className="text-right">β̂ₜ(S{i})</th>)}{Array.from({ length: N }, (_, i) => <th key={"g" + i} className="text-right">γₜ(S{i})</th>)}<th>Viterbi</th></tr></thead>
              <tbody>{result.stages.map((st: string, t: number) => (
                <tr key={t}><td>{t + 1}. {st}{result.student && <span className="ml-1 text-xs text-slate-500">({fmt(result.student.raw[t], 1)})</span>}</td><td><ObsChip o={result.observations[t]} /></td>
                  {result.forward.alpha_scaled[t].map((v: number, i: number) => <td key={"a" + i} className="num text-right">{v.toFixed(4)}</td>)}
                  <td className="num text-right text-slate-400">{result.forward.scaling[t].toFixed(4)}</td>
                  {result.backward.beta_scaled[t].map((v: number, i: number) => <td key={"b" + i} className="num text-right">{v.toFixed(4)}</td>)}
                  {result.posterior[t].map((v: number, i: number) => <td key={"g" + i} className="num text-right font-medium" style={{ color: v > 0.5 ? stateColor(i) : undefined }}>{v.toFixed(4)}</td>)}
                  <td><StateChip s={result.viterbi.path[t]} /></td></tr>))}</tbody>
            </table></div>
            <div className="p-4 text-xs leading-relaxed text-slate-400">
              α̂ₜ = normalised forward variable, cₜ = P(oₜ | o₁…oₜ₋₁) so log P(O) = Σ log cₜ; β̂ₜ = backward variable scaled by the same cₜ; γₜ(i) = α̂ₜ(i)·β̂ₜ(i) = P(zₜ = i | O). Viterbi maximises the joint path probability, so it can differ from the per-stage argmax of γ.
            </div>
          </Card>
        </>
      )}
    </div>
  );
}

function ComparisonTab({ m }: { m: any }) {
  const data = m.comparison.map((c: any) => ({ ...c, short: c.model.split(" (")[0].replace("Observed first-order ", "").replace(" categorical", "") }));
  const hmm = m.comparison[0];
  return (
    <div className="space-y-5">
      <Card title="Held-out sequence log-likelihood" sub={`Each model is fitted on ${fmtInt(m.n_train)} training sequences and scored on ${fmtInt(m.n_test)} unseen sequences. Higher (less negative) is better.`}>
        <div className="grid gap-4 lg:grid-cols-2">
          <ResponsiveContainer height={240}><BarChart data={data} layout="vertical" margin={{ left: 20 }}><CartesianGrid horizontal={false} /><XAxis type="number" {...axis} domain={["auto", "auto"]} /><YAxis type="category" dataKey="short" {...axis} width={110} />
            <Tooltip content={<ChartTip digits={4} />} cursor={{ fill: "rgba(255,255,255,0.03)" }} /><Bar dataKey="heldout_loglik_per_sequence" name="LL per sequence" radius={[0, 4, 4, 0]} barSize={22}>{data.map((d: any, i: number) => <Cell key={i} fill={d.model === m.best_heldout_model ? SERIES[2] : "#475569"} />)}</Bar></BarChart></ResponsiveContainer>
          <table className="tbl"><thead><tr><th>Model</th><th className="text-right">Params</th><th className="text-right">LL total</th><th className="text-right">LL / seq</th><th className="text-right">Perplexity</th></tr></thead>
            <tbody>{m.comparison.map((c: any) => <tr key={c.model}><td>{c.model}{c.model === m.best_heldout_model && <> <Badge tone="green">best</Badge></>}</td><td className="num text-right">{c.n_params}</td><td className="num text-right">{fmt(c.heldout_loglik_total, 1)}</td><td className="num text-right">{fmt(c.heldout_loglik_per_sequence, 4)}</td><td className="num text-right">{fmt(c.perplexity_per_observation, 4)}</td></tr>)}</tbody></table>
        </div>
      </Card>
      <Note>
        Result on this data: <b>{m.best_heldout_model}</b> has the highest held-out log-likelihood.
        {m.comparison.slice(1).map((c: any) => <span key={c.model}> HMM − {c.model}: <span className="num">{(hmm.heldout_loglik_total - c.heldout_loglik_total).toFixed(2)}</span>.</span>)}
        {" "}The i.i.d. baseline ignores order entirely; the observed Markov baseline lets each stage depend only on the previous observed level. The HMM explains correlation through a hidden state. A higher score for the HMM shows a better fit to these discretised sequences, not that the hidden states are real academic categories.
      </Note>
    </div>
  );
}
