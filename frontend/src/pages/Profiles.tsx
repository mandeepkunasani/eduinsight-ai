import { keepPreviousData, useQuery } from "@tanstack/react-query";
import { Search, UserRound } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router-dom";
import { Badge, ErrorBox, isNoDataset, Loading, NoDataset, PageHeader, Pagination } from "../components/ui";
import { api } from "../lib/api";
import { fmt, seriesColor } from "../lib/format";

export default function Profiles() {
  const [q, setQ] = useState("");
  const [risk, setRisk] = useState("all");
  const [page, setPage] = useState(1);
  const { data, isLoading, error } = useQuery({
    queryKey: ["profiles", q, risk, page],
    queryFn: () => api.get<any>("/api/students", { search: q, risk, page, page_size: 24, sort_by: "student_id" }), placeholderData: keepPreviousData,
  });
  if (isNoDataset(error)) return <><PageHeader title="Student Profiles" icon={UserRound} /><NoDataset /></>;
  return (
    <div className="space-y-5">
      <PageHeader title="Student Profiles" icon={UserRound} sub="Find a student to see scores, cluster memberships, GMM probabilities and HMM progression" />
      <div className="card card-pad flex flex-wrap gap-3">
        <div className="relative min-w-[260px] flex-1"><Search className="absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
          <input className="input pl-9" placeholder="Search by Student ID, name or email" value={q} onChange={(e) => { setQ(e.target.value); setPage(1); }} /></div>
        <select className="input w-48" value={risk} onChange={(e) => { setRisk(e.target.value); setPage(1); }}><option value="all">All students</option><option value="at_risk">At risk</option><option value="not_at_risk">Not at risk</option></select>
      </div>
      {error ? <ErrorBox error={error} /> : isLoading || !data ? <Loading /> : (
        <>
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-3 2xl:grid-cols-4">
            {data.items.map((s: any) => (
              <Link key={s.id} to={`/students/${s.id}`} className="card card-pad group transition hover:-translate-y-0.5 hover:border-blue-400/30">
                <div className="flex items-center gap-3">
                  <div className="grid h-10 w-10 place-items-center rounded-xl bg-white/[0.05] text-sm font-semibold text-slate-200 ring-1 ring-white/10">{[s.first_name?.[0], s.last_name?.[0]].filter(Boolean).join("") || "?"}</div>
                  <div className="min-w-0"><p className="truncate font-medium text-white group-hover:text-blue-200">{[s.first_name, s.last_name].filter(Boolean).join(" ") || s.student_id}</p><p className="num text-xs text-slate-500">{s.student_id}</p></div>
                  <div className="ml-auto">{s.at_risk ? <Badge tone="red">At risk</Badge> : s.at_risk === false ? <Badge tone="blue">OK</Badge> : null}</div>
                </div>
                <div className="mt-3 grid grid-cols-3 gap-2 text-center text-xs">
                  <div><p className="text-slate-500">Attendance</p><p className="num text-slate-200">{fmt(s.attendance)}</p></div>
                  <div><p className="text-slate-500">Final</p><p className="num text-slate-200">{fmt(s.final_score)}</p></div>
                  <div><p className="text-slate-500">K-Means</p><p className="flex items-center justify-center gap-1 text-slate-200">{s.kmeans_cluster !== null && s.kmeans_cluster !== undefined ? <><span className="h-2 w-2 rounded-full" style={{ background: seriesColor(s.kmeans_cluster) }} />{s.kmeans_cluster}</> : "—"}</p></div>
                </div>
              </Link>
            ))}
          </div>
          <div className="card"><Pagination page={data.page} pages={data.pages} total={data.total} onPage={setPage} /></div>
        </>
      )}
    </div>
  );
}
