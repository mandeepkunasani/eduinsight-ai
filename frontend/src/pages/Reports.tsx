import { useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, FileSpreadsheet, FileText, Loader2, Sheet, Trash2 } from "lucide-react";
import { useState } from "react";
import { Badge, Card, Empty, PageHeader, useToast } from "../components/ui";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";
import { dt } from "../lib/format";

const TYPES = [
  { id: "overall", title: "Overall student performance", desc: "Dataset, preprocessing, descriptive statistics, grades, at-risk summary" },
  { id: "clustering", title: "Clustering analysis (K-Means)", desc: "Elbow, silhouette, metrics, cluster profiles, PCA scatter" },
  { id: "gmm", title: "GMM analysis", desc: "BIC/AIC sweep, EM convergence, posterior confidence, components" },
  { id: "hierarchical", title: "Hierarchical clustering", desc: "Dendrogram, Ward clusters, ARI vs K-Means and GMM" },
  { id: "pca", title: "PCA", desc: "Explained variance, scree plot, loadings, 2-D projection" },
  { id: "hmm", title: "HMM analysis", desc: "π, A, B, convergence, Viterbi occupancy, baseline comparison" },
  { id: "at_risk", title: "At-risk students", desc: "Rule-based label, profiles, cross-tabs, lowest-scoring students" },
  { id: "complete", title: "Complete project analysis", desc: "Every section above in one document" },
] as const;
const FORMATS = [{ id: "pdf", label: "PDF", icon: FileText }, { id: "xlsx", label: "Excel", icon: FileSpreadsheet }, { id: "csv", label: "CSV", icon: Sheet }] as const;

export default function Reports() {
  const toast = useToast();
  const qc = useQueryClient();
  const { user, isAdmin } = useAuth();
  const [busy, setBusy] = useState<string | null>(null);
  const { data = [] } = useQuery({ queryKey: ["reports"], queryFn: () => api.get<any[]>("/api/reports") });

  const gen = async (type: string, format: string) => {
    setBusy(type + format);
    try {
      const r = await api.post<any>("/api/reports/generate", { report_type: type, format });
      toast(`${r.title} (${format.toUpperCase()}) ready`);
      qc.invalidateQueries({ queryKey: ["reports"] });
      await api.download(`/api/reports/${r.id}/download`, undefined, r.filename);
    } catch (e) { toast((e as Error).message, "err"); }
    setBusy(null);
  };
  const del = async (id: number) => { try { await api.del(`/api/reports/${id}`); qc.invalidateQueries({ queryKey: ["reports"] }); } catch (e) { toast((e as Error).message, "err"); } };

  return (
    <div className="space-y-5">
      <PageHeader title="Reports" icon={FileText} sub="Generated from stored model results at the moment you click — includes project title, date, methodology, metrics, charts, interpretation and limitations" />
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        {TYPES.map((t) => (
          <div key={t.id} className="card card-pad flex flex-col">
            <p className="font-medium text-white">{t.title}</p>
            <p className="mt-1 flex-1 text-xs text-slate-400">{t.desc}</p>
            <div className="mt-4 grid grid-cols-3 gap-2">
              {FORMATS.map((f) => (
                <button key={f.id} className="btn-ghost px-2 py-1.5 text-xs" disabled={busy !== null} onClick={() => gen(t.id, f.id)}>
                  {busy === t.id + f.id ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <f.icon className="h-3.5 w-3.5" />}{f.label}
                </button>))}
            </div>
          </div>
        ))}
      </div>
      <Card title="Generated reports" sub="Stored in the database; downloadable by any signed-in user" pad={false}>
        {!data.length ? <Empty icon={FileText} title="No reports yet">Pick a report type and a format above.</Empty> : (
          <div className="overflow-x-auto"><table className="tbl">
            <thead><tr><th>Report</th><th>Format</th><th>Created</th><th>By</th><th className="text-right">Size</th><th className="text-right">Actions</th></tr></thead>
            <tbody>{data.map((r) => (
              <tr key={r.id}><td className="text-slate-100">{r.title}<p className="num text-[11px] text-slate-500">{r.filename}</p></td><td><Badge tone={r.format === "pdf" ? "red" : r.format === "xlsx" ? "green" : "blue"}>{r.format.toUpperCase()}</Badge></td>
                <td>{dt(r.created_at)}</td><td>{r.created_by ?? "—"}</td><td className="num text-right">{(r.size_bytes / 1024).toFixed(0)} KB</td>
                <td className="text-right"><div className="inline-flex gap-1">
                  <button className="btn-ghost px-2 py-1" onClick={() => api.download(`/api/reports/${r.id}/download`, undefined, r.filename).catch((e) => toast(e.message, "err"))}><Download className="h-3.5 w-3.5" /></button>
                  {(isAdmin || r.created_by === user?.name) && <button className="btn-danger px-2 py-1" onClick={() => del(r.id)}><Trash2 className="h-3.5 w-3.5" /></button>}
                </div></td></tr>))}</tbody>
          </table></div>
        )}
      </Card>
    </div>
  );
}
