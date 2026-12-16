import { keepPreviousData, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowDown, ArrowUp, Download, Eye, Pencil, Search, Trash2, Users } from "lucide-react";
import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { Badge, ClusterChip, ErrorBox, isNoDataset, Loading, Modal, NoDataset, PageHeader, Pagination, useToast } from "../components/ui";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";
import { FEATURES, fmt, seriesColor, stateColor } from "../lib/format";

export interface StudentRow {
  id: number; student_id: string; first_name: string | null; last_name: string | null; email: string | null;
  attendance: number | null; assignments_avg: number | null; quizzes_avg: number | null; midterm_score: number | null;
  projects_score: number | null; participation_score: number | null; final_score: number | null; total_score: number | null;
  grade: string | null; at_risk: boolean | null; kmeans_cluster?: number | null; hmm_state?: number | null;
}
interface Page { items: StudentRow[]; total: number; page: number; pages: number; grades: string[] }

const COLS: { key: keyof StudentRow; label: string; num?: boolean }[] = [
  { key: "student_id", label: "Student ID" }, { key: "last_name", label: "Name" },
  ...FEATURES.map((f) => ({ key: f.key as keyof StudentRow, label: f.short, num: true })),
  { key: "final_score", label: "Final", num: true }, { key: "total_score", label: "Total", num: true }, { key: "grade", label: "Grade" },
];

function useDebounced<T>(v: T, ms = 300) {
  const [d, setD] = useState(v);
  useEffect(() => { const t = setTimeout(() => setD(v), ms); return () => clearTimeout(t); }, [v, ms]);
  return d;
}

export default function Students() {
  const { isAdmin } = useAuth();
  const nav = useNavigate();
  const qc = useQueryClient();
  const toast = useToast();
  const [search, setSearch] = useState("");
  const [grade, setGrade] = useState("");
  const [risk, setRisk] = useState<"all" | "at_risk" | "not_at_risk">("all");
  const [minAtt, setMinAtt] = useState("");
  const [maxAtt, setMaxAtt] = useState("");
  const [sort, setSort] = useState<{ by: string; dir: "asc" | "desc" }>({ by: "row_number", dir: "asc" });
  const [page, setPage] = useState(1);
  const [editing, setEditing] = useState<StudentRow | null>(null);
  const [deleting, setDeleting] = useState<StudentRow | null>(null);
  const q = useDebounced(search);
  const params = { search: q, grade, risk, min_att: minAtt, max_att: maxAtt };
  useEffect(() => setPage(1), [q, grade, risk, minAtt, maxAtt, sort.by, sort.dir]);

  const { data, isLoading, error, isFetching } = useQuery({
    queryKey: ["students", params, sort, page],
    queryFn: () => api.get<Page>("/api/students", { ...params, page, page_size: 25, sort_by: sort.by, sort_dir: sort.dir }),
    placeholderData: keepPreviousData,
  });

  const toggleSort = (k: string) => setSort((s) => ({ by: k, dir: s.by === k && s.dir === "asc" ? "desc" : "asc" }));

  const save = async () => {
    if (!editing) return;
    const { id, student_id, at_risk, kmeans_cluster, hmm_state, ...body } = editing;
    try {
      await api.put(`/api/students/${id}`, body);
      toast(`Student ${student_id} updated. Re-run models to include the change.`);
      setEditing(null); qc.invalidateQueries();
    } catch (e) { toast((e as Error).message, "err"); }
  };
  const remove = async () => {
    if (!deleting) return;
    try { await api.del(`/api/students/${deleting.id}`); toast(`Student ${deleting.student_id} deleted`); setDeleting(null); qc.invalidateQueries(); }
    catch (e) { toast((e as Error).message, "err"); }
  };

  if (isNoDataset(error)) return <><PageHeader title="Student Database" icon={Users} /><NoDataset /></>;

  return (
    <div className="space-y-5">
      <PageHeader title="Student Database" icon={Users} sub="Server-side search, filtering, sorting and pagination over the active dataset"
        actions={<button className="btn-ghost" onClick={() => api.download("/api/students/export", params, "students.csv").catch((e) => toast(e.message, "err"))}><Download className="h-4 w-4" />Export CSV</button>} />

      <div className="card card-pad grid gap-3 sm:grid-cols-2 lg:grid-cols-6">
        <label className="relative lg:col-span-2"><span className="label">Search</span>
          <Search className="pointer-events-none absolute left-3 top-[34px] h-4 w-4 text-slate-500" />
          <input className="input pl-9" placeholder="Student ID, name or email" value={search} onChange={(e) => setSearch(e.target.value)} /></label>
        <label><span className="label">Grade</span>
          <select className="input" value={grade} onChange={(e) => setGrade(e.target.value)}><option value="">All grades</option>{data?.grades.map((g) => <option key={g}>{g}</option>)}</select></label>
        <label><span className="label">Risk status</span>
          <select className="input" value={risk} onChange={(e) => setRisk(e.target.value as any)}><option value="all">All students</option><option value="at_risk">At risk (Final &lt; 50)</option><option value="not_at_risk">Not at risk</option></select></label>
        <label><span className="label">Attendance ≥</span><input className="input num" type="number" min={0} max={100} value={minAtt} onChange={(e) => setMinAtt(e.target.value)} placeholder="0" /></label>
        <label><span className="label">Attendance ≤</span><input className="input num" type="number" min={0} max={100} value={maxAtt} onChange={(e) => setMaxAtt(e.target.value)} placeholder="100" /></label>
      </div>

      <div className="card overflow-hidden">
        {error ? <div className="p-4"><ErrorBox error={error} /></div> : isLoading || !data ? <Loading /> : (
          <>
            <div className={`max-h-[65vh] overflow-auto transition-opacity ${isFetching ? "opacity-60" : ""}`}>
              <table className="tbl">
                <thead><tr>
                  {COLS.map((c) => (
                    <th key={c.key} className={c.num ? "text-right" : ""}>
                      <button className="inline-flex items-center gap-1 hover:text-white" onClick={() => toggleSort(c.key)}>
                        {c.label}{sort.by === c.key && (sort.dir === "asc" ? <ArrowUp className="h-3 w-3" /> : <ArrowDown className="h-3 w-3" />)}
                      </button>
                    </th>))}
                  <th>K-Means</th><th>HMM</th><th>Status</th><th className="text-right">Actions</th>
                </tr></thead>
                <tbody>
                  {data.items.map((s) => (
                    <tr key={s.id} className="cursor-pointer" onClick={() => nav(`/students/${s.id}`)}>
                      <td className="num text-slate-400">{s.student_id}</td>
                      <td className="text-slate-100">{[s.first_name, s.last_name].filter(Boolean).join(" ") || "—"}</td>
                      {FEATURES.map((f) => <td key={f.key} className="num text-right">{fmt(s[f.key] as number | null)}</td>)}
                      <td className="num text-right font-medium text-slate-100">{fmt(s.final_score)}</td>
                      <td className="num text-right">{fmt(s.total_score)}</td>
                      <td>{s.grade ?? "—"}</td>
                      <td><ClusterChip id={s.kmeans_cluster} color={seriesColor(s.kmeans_cluster ?? 0)} /></td>
                      <td><ClusterChip id={s.hmm_state} color={stateColor(s.hmm_state ?? 0)} /></td>
                      <td>{s.at_risk === null ? <Badge>n/a</Badge> : s.at_risk ? <Badge tone="red">At risk</Badge> : <Badge tone="blue">Not at risk</Badge>}</td>
                      <td className="text-right" onClick={(e) => e.stopPropagation()}>
                        <div className="inline-flex gap-1">
                          <button className="btn-ghost px-2 py-1" title="View profile" onClick={() => nav(`/students/${s.id}`)}><Eye className="h-3.5 w-3.5" /></button>
                          {isAdmin && <button className="btn-ghost px-2 py-1" title="Edit" onClick={() => setEditing({ ...s })}><Pencil className="h-3.5 w-3.5" /></button>}
                          {isAdmin && <button className="btn-danger px-2 py-1" title="Delete" onClick={() => setDeleting(s)}><Trash2 className="h-3.5 w-3.5" /></button>}
                        </div>
                      </td>
                    </tr>
                  ))}
                  {data.items.length === 0 && <tr><td colSpan={COLS.length + 4} className="py-10 text-center text-slate-500">No students match these filters.</td></tr>}
                </tbody>
              </table>
            </div>
            <Pagination page={data.page} pages={data.pages} total={data.total} onPage={setPage} />
          </>
        )}
      </div>

      <Modal open={!!editing} title={`Edit ${editing?.student_id}`} onClose={() => setEditing(null)}
        footer={<><button className="btn-ghost" onClick={() => setEditing(null)}>Cancel</button><button className="btn-primary" onClick={save}>Save changes</button></>}>
        {editing && (
          <div className="grid grid-cols-2 gap-3">
            {(["first_name", "last_name", "email", "grade"] as const).map((k) => (
              <label key={k}><span className="label">{k.replace("_", " ")}</span><input className="input" value={(editing[k] as string) ?? ""} onChange={(e) => setEditing({ ...editing, [k]: e.target.value || null })} /></label>))}
            {[...FEATURES.map((f) => ({ k: f.key, l: f.label })), { k: "final_score", l: "Final_Score" }, { k: "total_score", l: "Total_Score" }].map(({ k, l }) => (
              <label key={k}><span className="label">{l}</span><input className="input num" type="number" step="0.01" min={0}
                value={(editing as any)[k] ?? ""} onChange={(e) => setEditing({ ...editing, [k]: e.target.value === "" ? null : Number(e.target.value) })} /></label>))}
            <p className="col-span-2 text-xs text-slate-500">Edits mark existing model results as out of date; re-run the models to include them.</p>
          </div>
        )}
      </Modal>
      <Modal open={!!deleting} title="Delete student record?" onClose={() => setDeleting(null)}
        footer={<><button className="btn-ghost" onClick={() => setDeleting(null)}>Cancel</button><button className="btn-danger" onClick={remove}><Trash2 className="h-4 w-4" />Delete</button></>}>
        <p className="text-sm text-slate-300">This permanently removes <b>{deleting?.student_id}</b> and its stored model results from the database.</p>
      </Modal>
    </div>
  );
}
