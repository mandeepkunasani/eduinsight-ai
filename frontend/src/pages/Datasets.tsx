import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { CheckCircle2, Database, Download, FileSpreadsheet, Loader2, Power, Trash2, UploadCloud, XCircle } from "lucide-react";
import { useRef, useState } from "react";
import { Badge, Card, Empty, ErrorBox, Kpi, Loading, Modal, Note, PageHeader, useToast } from "../components/ui";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";
import { dt, fmt, fmtInt } from "../lib/format";

interface Ds { id: number; dataset_name: string; original_filename: string; total_rows: number; total_columns: number; valid_rows: number; upload_date: string; uploaded_by: string | null; is_active: boolean }
interface Col { name: string; dtype: string; kind: string; missing: number; missing_pct: number; unique: number; mapped_to: string | null; used_in_models: boolean }
interface Summary {
  total_rows: number; total_columns: number; valid_rows: number; columns: Col[]; numerical_columns: string[]; categorical_columns: string[];
  missing_total: number; missing_by_column: Record<string, number>; duplicates: { exact_duplicate_rows: number; duplicate_student_ids: number };
  cleaning: Record<string, any>; describe: Record<string, Record<string, number | null>>; preview: Record<string, unknown>[];
  validation: { required_features: string[]; missing_features: string[]; has_student_id: boolean; has_final_score: boolean; excluded_from_models: string[]; is_valid: boolean };
  warnings: string[]; categorical_summary: Record<string, { value: string; count: number }[]>;
}
interface Hist { id: number; original_filename: string; uploaded_at: string; status: string; message: string; rows: number | null; uploaded_by: string | null }

export default function Datasets() {
  const { isAdmin } = useAuth();
  const qc = useQueryClient();
  const toast = useToast();
  const fileRef = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("");
  const [replace, setReplace] = useState(true);
  const [busy, setBusy] = useState(false);
  const [uploadErr, setUploadErr] = useState<unknown>(null);
  const [drag, setDrag] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);
  const [del, setDel] = useState<Ds | null>(null);

  const list = useQuery({ queryKey: ["datasets"], queryFn: () => api.get<Ds[]>("/api/datasets") });
  const history = useQuery({ queryKey: ["upload-history"], queryFn: () => api.get<Hist[]>("/api/datasets/history") });
  const active = list.data?.find((d) => d.is_active);
  const showId = selected ?? active?.id ?? null;
  const preview = useQuery({ queryKey: ["dataset-preview", showId], queryFn: () => api.get<{ dataset: Ds; summary: Summary; preprocessing: any }>(`/api/datasets/${showId}/preview`), enabled: showId !== null });

  const upload = async () => {
    if (!file) return;
    setBusy(true); setUploadErr(null);
    const fd = new FormData(); fd.append("file", file); fd.append("replace", String(replace)); if (name) fd.append("dataset_name", name);
    try {
      const r = await api.upload<{ dataset: Ds }>("/api/datasets/upload", fd);
      toast(`Imported ${r.dataset.valid_rows.toLocaleString()} students from ${r.dataset.original_filename}`);
      setFile(null); setName(""); setSelected(null); qc.invalidateQueries();
    } catch (e) { setUploadErr(e); }
    setBusy(false);
  };

  const act = async (d: Ds) => { try { await api.post(`/api/datasets/${d.id}/activate`); toast(`${d.dataset_name} is now active`); setSelected(null); qc.invalidateQueries(); } catch (e) { toast((e as Error).message, "err"); } };
  const remove = async () => { if (!del) return; try { await api.del(`/api/datasets/${del.id}`); toast("Dataset deleted"); setDel(null); setSelected(null); qc.invalidateQueries(); } catch (e) { toast((e as Error).message, "err"); } };

  const s = preview.data?.summary;
  return (
    <div className="space-y-6">
      <PageHeader title="Dataset Management" icon={Database} sub="Upload student_data.csv, validate it, and store cleaned records in PostgreSQL" />

      {isAdmin && (
        <Card title="Upload CSV" sub="Required model columns: Attendance (%), Assignments_Avg, Quizzes_Avg, Midterm_Score, Projects_Score, Participation_Score">
          <div className="grid gap-4 lg:grid-cols-3">
            <div onDragOver={(e) => { e.preventDefault(); setDrag(true); }} onDragLeave={() => setDrag(false)}
              onDrop={(e) => { e.preventDefault(); setDrag(false); const f = e.dataTransfer.files[0]; if (f) setFile(f); }}
              onClick={() => fileRef.current?.click()}
              className={clsx("col-span-2 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-10 text-center transition",
                drag ? "border-blue-400 bg-blue-500/10" : "border-white/10 hover:border-blue-400/50 hover:bg-white/[0.02]")}>
              <input ref={fileRef} type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => setFile(e.target.files?.[0] ?? null)} />
              {file ? <><FileSpreadsheet className="h-9 w-9 text-blue-300" /><p className="mt-2 font-medium text-white">{file.name}</p><p className="text-xs text-slate-400">{(file.size / 1024).toFixed(0)} KB · click to change</p></>
                : <><UploadCloud className="h-9 w-9 text-slate-400" /><p className="mt-2 font-medium text-slate-200">Drop student_data.csv here or click to browse</p><p className="text-xs text-slate-500">CSV only · validated server-side with pandas</p></>}
            </div>
            <div className="space-y-3">
              <label className="block"><span className="label">Dataset name (optional)</span><input className="input" value={name} onChange={(e) => setName(e.target.value)} placeholder="e.g. Kaggle student_data" /></label>
              <label className="flex items-start gap-2 text-sm text-slate-300"><input type="checkbox" className="mt-1 accent-blue-500" checked={replace} onChange={(e) => setReplace(e.target.checked)} />
                <span>Replace the current dataset<span className="block text-xs text-slate-500">Deletes the active dataset and its model results. Untick to keep it in the dataset list.</span></span></label>
              <button className="btn-primary w-full" disabled={!file || busy} onClick={upload}>{busy ? <><Loader2 className="h-4 w-4 animate-spin" />Validating & importing…</> : <><UploadCloud className="h-4 w-4" />Upload & import</>}</button>
              {uploadErr ? <ErrorBox error={uploadErr} /> : null}
            </div>
          </div>
        </Card>
      )}

      <Card title="Datasets" sub="Exactly one dataset is active; every page reads from it" pad={false}>
        {list.isLoading ? <Loading /> : !list.data?.length ? <Empty icon={Database} title="No datasets yet">{isAdmin ? "Upload student_data.csv above." : "An administrator needs to upload the dataset."}</Empty> : (
          <div className="overflow-x-auto"><table className="tbl">
            <thead><tr><th>Name</th><th>File</th><th className="text-right">Rows</th><th className="text-right">Columns</th><th className="text-right">Valid</th><th>Uploaded</th><th>By</th><th>Status</th><th className="text-right">Actions</th></tr></thead>
            <tbody>{list.data.map((d) => (
              <tr key={d.id} className={clsx("cursor-pointer", showId === d.id && "bg-blue-500/[0.05]")} onClick={() => setSelected(d.id)}>
                <td className="font-medium text-slate-100">{d.dataset_name}</td><td className="text-slate-400">{d.original_filename}</td>
                <td className="num text-right">{fmtInt(d.total_rows)}</td><td className="num text-right">{d.total_columns}</td><td className="num text-right">{fmtInt(d.valid_rows)}</td>
                <td>{dt(d.upload_date)}</td><td>{d.uploaded_by ?? "—"}</td>
                <td>{d.is_active ? <Badge tone="green">Active</Badge> : <Badge>Inactive</Badge>}</td>
                <td className="text-right" onClick={(e) => e.stopPropagation()}><div className="inline-flex gap-1">
                  <button className="btn-ghost px-2 py-1" title="Download processed dataset" onClick={() => api.download(`/api/datasets/${d.id}/download`).catch((e) => toast(e.message, "err"))}><Download className="h-3.5 w-3.5" /></button>
                  {isAdmin && !d.is_active && <button className="btn-ghost px-2 py-1" title="Make active" onClick={() => act(d)}><Power className="h-3.5 w-3.5" /></button>}
                  {isAdmin && <button className="btn-danger px-2 py-1" title="Delete" onClick={() => setDel(d)}><Trash2 className="h-3.5 w-3.5" /></button>}
                </div></td>
              </tr>))}</tbody>
          </table></div>
        )}
      </Card>

      {preview.isLoading && showId !== null && <Loading />}
      {s && (
        <>
          <div className="grid grid-cols-2 gap-4 md:grid-cols-4 xl:grid-cols-6">
            <Kpi label="Total records" value={fmtInt(s.total_rows)} /><Kpi label="Total columns" value={s.total_columns} />
            <Kpi label="Valid records stored" value={fmtInt(s.valid_rows)} tone="teal" /><Kpi label="Missing cells" value={fmtInt(s.missing_total)} tone="amber" />
            <Kpi label="Exact duplicate rows" value={fmtInt(s.duplicates.exact_duplicate_rows)} tone="violet" /><Kpi label="Repeated Student_IDs" value={fmtInt(s.duplicates.duplicate_student_ids)} tone="violet" />
          </div>

          <div className="grid gap-4 xl:grid-cols-3">
            <Card title="Validation" sub="Required ML columns and exclusions">
              <div className="space-y-2 text-sm">
                {s.validation.required_features.map((f) => (
                  <div key={f} className="flex items-center justify-between"><span className="text-slate-300">{f}</span>
                    {s.validation.missing_features.includes(f) ? <XCircle className="h-4 w-4 text-red-400" /> : <CheckCircle2 className="h-4 w-4 text-emerald-400" />}</div>))}
                <div className="border-t border-white/[0.06] pt-2 text-xs text-slate-400">
                  Student_ID: {s.validation.has_student_id ? "found" : "missing (row numbers used)"} · Final_Score: {s.validation.has_final_score ? "found (at-risk rule enabled)" : "missing"}
                </div>
                <Note>Never used as model inputs: {s.validation.excluded_from_models.join(", ")}.</Note>
                {s.warnings.map((w) => <Note key={w} tone="warn">{w}</Note>)}
              </div>
            </Card>
            <Card title="Cleaning applied" sub="What the importer changed before storing records" className="xl:col-span-2">
              <div className="grid gap-3 text-sm sm:grid-cols-3">
                <Stat k="Exact duplicates removed" v={s.cleaning.removed_exact_duplicates} /><Stat k="Repeated IDs removed" v={s.cleaning.removed_duplicate_ids} />
                <Stat k="Rows without any feature" v={s.cleaning.removed_rows_without_features} />
              </div>
              <p className="mb-2 mt-4 text-xs font-medium text-slate-400">Missing feature values after cleaning (imputed with the column median for modelling only; stored as NULL)</p>
              <div className="flex flex-wrap gap-2">{Object.entries(s.cleaning.feature_missing_after_cleaning_imputed_with_median || {}).map(([k, v]) => <Badge key={k} tone={(v as number) > 0 ? "amber" : "slate"}>{k}: {String(v)}</Badge>)}</div>
              {Object.keys(s.cleaning.invalid_values_set_to_missing || {}).length > 0 && (
                <><p className="mb-2 mt-4 text-xs font-medium text-slate-400">Invalid values treated as missing</p>
                  <div className="flex flex-wrap gap-2">{Object.entries(s.cleaning.invalid_values_set_to_missing).map(([k, v]: any) => <Badge key={k} tone="red">{k}: {v.non_numeric} non-numeric, {v.out_of_range} out of range</Badge>)}</div></>)}
              {preview.data?.preprocessing?.scaler && (
                <><p className="mb-2 mt-4 text-xs font-medium text-slate-400">Fitted StandardScaler (stored for reproducibility)</p>
                  <div className="overflow-x-auto"><table className="tbl"><thead><tr><th>Feature</th><th className="text-right">Median</th><th className="text-right">Mean</th><th className="text-right">Std</th></tr></thead><tbody>
                    {preview.data.preprocessing.features.map((f: string, i: number) => <tr key={f}><td>{preview.data.preprocessing.feature_labels[i]}</td><td className="num text-right">{fmt(preview.data.preprocessing.imputation.values[f], 2)}</td><td className="num text-right">{fmt(preview.data.preprocessing.scaler.mean[i], 3)}</td><td className="num text-right">{fmt(preview.data.preprocessing.scaler.scale[i], 3)}</td></tr>)}
                  </tbody></table></div></>)}
            </Card>
          </div>

          <Card title="Columns & data types" sub={`${s.numerical_columns.length} numerical · ${s.categorical_columns.length} categorical`} pad={false}>
            <div className="overflow-x-auto"><table className="tbl">
              <thead><tr><th>Column</th><th>Pandas dtype</th><th>Kind</th><th className="text-right">Missing</th><th className="text-right">Missing %</th><th className="text-right">Unique</th><th>Mapped to</th><th>Model input</th><th className="text-right">Mean</th><th className="text-right">Min</th><th className="text-right">Max</th></tr></thead>
              <tbody>{s.columns.map((c) => { const d = s.describe[c.name]; return (
                <tr key={c.name}><td className="font-medium text-slate-100">{c.name}</td><td className="num text-slate-400">{c.dtype}</td>
                  <td><Badge tone={c.kind === "numerical" ? "blue" : "violet"}>{c.kind}</Badge></td>
                  <td className={clsx("num text-right", c.missing > 0 && "text-amber-300")}>{fmtInt(c.missing)}</td><td className="num text-right">{c.missing_pct.toFixed(2)}</td>
                  <td className="num text-right">{fmtInt(c.unique)}</td><td className="num text-slate-400">{c.mapped_to ?? "extra"}</td>
                  <td>{c.used_in_models ? <Badge tone="green">Yes</Badge> : <span className="text-slate-600">No</span>}</td>
                  <td className="num text-right">{d ? fmt(d.mean, 2) : "—"}</td><td className="num text-right">{d ? fmt(d.min, 2) : "—"}</td><td className="num text-right">{d ? fmt(d.max, 2) : "—"}</td></tr>); })}</tbody>
            </table></div>
          </Card>

          <Card title="First 10 records" sub="Exactly as read from the uploaded file" pad={false}>
            <div className="overflow-x-auto"><table className="tbl">
              <thead><tr>{s.columns.map((c) => <th key={c.name}>{c.name}</th>)}</tr></thead>
              <tbody>{s.preview.map((r, i) => <tr key={i}>{s.columns.map((c) => <td key={c.name} className={typeof r[c.name] === "number" ? "num" : ""}>{r[c.name] === null ? <span className="text-amber-400/70">null</span> : String(r[c.name])}</td>)}</tr>)}</tbody>
            </table></div>
          </Card>

          {Object.keys(s.categorical_summary).length > 0 && (
            <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-3">
              {Object.entries(s.categorical_summary).map(([col, vals]) => (
                <Card key={col} title={col} sub="Top values">
                  <div className="space-y-1.5">{vals.slice(0, 6).map((v) => { const max = vals[0].count || 1; return (
                    <div key={v.value} className="text-xs"><div className="flex justify-between text-slate-300"><span className="truncate">{v.value}</span><span className="num">{fmtInt(v.count)}</span></div>
                      <div className="mt-0.5 h-1.5 rounded-full bg-white/[0.05]"><div className="h-full rounded-full bg-violet-400/70" style={{ width: `${(v.count / max) * 100}%` }} /></div></div>); })}</div>
                </Card>))}
            </div>
          )}
        </>
      )}

      <Card title="Upload history" sub="Every attempt, including rejected files" pad={false}>
        {history.data?.length ? (
          <div className="max-h-80 overflow-auto"><table className="tbl">
            <thead><tr><th>When</th><th>File</th><th>Status</th><th className="text-right">Rows</th><th>By</th><th>Message</th></tr></thead>
            <tbody>{history.data.map((h) => (
              <tr key={h.id}><td>{dt(h.uploaded_at)}</td><td className="text-slate-100">{h.original_filename}</td>
                <td><Badge tone={h.status === "success" ? "green" : h.status === "failed" ? "red" : "amber"}>{h.status}</Badge></td>
                <td className="num text-right">{fmtInt(h.rows)}</td><td>{h.uploaded_by ?? "—"}</td><td className="max-w-xl whitespace-normal text-xs text-slate-400">{h.message}</td></tr>))}</tbody>
          </table></div>
        ) : <Empty title="No uploads yet" />}
      </Card>

      <Modal open={!!del} title="Delete dataset?" onClose={() => setDel(null)}
        footer={<><button className="btn-ghost" onClick={() => setDel(null)}>Cancel</button><button className="btn-danger" onClick={remove}><Trash2 className="h-4 w-4" />Delete dataset</button></>}>
        <p className="text-sm text-slate-300">Deleting <b>{del?.dataset_name}</b> removes its {fmtInt(del?.valid_rows)} student records and every model result computed from it.</p>
      </Modal>
    </div>
  );
}

function Stat({ k, v }: { k: string; v: number }) {
  return <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3"><p className="text-xs text-slate-400">{k}</p><p className="num mt-1 text-lg font-semibold text-white">{fmtInt(v)}</p></div>;
}
