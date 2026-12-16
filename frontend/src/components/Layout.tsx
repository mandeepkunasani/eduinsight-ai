import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import {
  AlertTriangle, BarChart3, Bell, BookOpen, Boxes, Database, FileText, GitCompareArrows, LayoutDashboard, LogOut,
  Menu, Network, Search, Settings, UserRound, Users, Workflow, X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useNavigate } from "react-router-dom";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";
import { dt, fmtInt } from "../lib/format";

const NAV = [
  { to: "/", label: "Overview", icon: LayoutDashboard },
  { to: "/students", label: "Student Database", icon: Users },
  { to: "/datasets", label: "Dataset Management", icon: Database },
  { to: "/analytics", label: "Data Analytics", icon: BarChart3 },
  { to: "/clustering", label: "Clustering Analysis", icon: Boxes },
  { to: "/hmm", label: "HMM Analysis", icon: Workflow },
  { to: "/at-risk", label: "At-Risk Analysis", icon: AlertTriangle },
  { to: "/profiles", label: "Student Profiles", icon: UserRound },
  { to: "/comparison", label: "Model Comparison", icon: GitCompareArrows },
  { to: "/algorithms", label: "Algorithm Details", icon: BookOpen },
  { to: "/reports", label: "Reports", icon: FileText },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function Logo({ compact = false }: { compact?: boolean }) {
  return (
    <div className="flex items-center gap-2.5">
      <div className="grid h-9 w-9 place-items-center rounded-xl bg-gradient-to-br from-blue-500 to-violet-600 shadow-lg shadow-violet-900/40">
        <Network className="h-5 w-5 text-white" />
      </div>
      {!compact && <div className="leading-tight"><p className="font-semibold tracking-tight text-white">EduInsight <span className="text-violet-300">AI</span></p><p className="text-[10px] uppercase tracking-[0.14em] text-slate-500">Academic analytics</p></div>}
    </div>
  );
}

interface ActiveDs { id: number; dataset_name: string; valid_rows: number; upload_date: string }
interface Notif { id: string; kind: string; status: string; time: string; title: string; detail: string }
interface StudentHit { id: number; student_id: string; first_name: string | null; last_name: string | null; final_score: number | null }

function GlobalSearch() {
  const [q, setQ] = useState("");
  const [open, setOpen] = useState(false);
  const nav = useNavigate();
  const { data } = useQuery({
    queryKey: ["search", q],
    queryFn: () => api.get<{ items: StudentHit[] }>("/api/students", { search: q, page_size: 8 }),
    enabled: q.trim().length >= 2,
  });
  return (
    <div className="relative w-full max-w-md">
      <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
      <input className="input pl-9" placeholder="Search students by ID or name…" value={q}
        onChange={(e) => { setQ(e.target.value); setOpen(true); }} onFocus={() => setOpen(true)} onBlur={() => setTimeout(() => setOpen(false), 150)} />
      {open && q.trim().length >= 2 && (
        <div className="card absolute left-0 right-0 top-11 z-40 overflow-hidden p-1">
          {data?.items.length ? data.items.map((s) => (
            <button key={s.id} className="flex w-full items-center justify-between rounded-lg px-3 py-2 text-left text-sm hover:bg-white/[0.05]"
              onMouseDown={() => { nav(`/students/${s.id}`); setQ(""); }}>
              <span><span className="num text-slate-400">{s.student_id}</span> <span className="text-slate-200">{[s.first_name, s.last_name].filter(Boolean).join(" ")}</span></span>
              <span className="num text-xs text-slate-500">Final {s.final_score ?? "—"}</span>
            </button>
          )) : <p className="px-3 py-2 text-sm text-slate-500">No matches</p>}
        </div>
      )}
    </div>
  );
}

function Notifications() {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  const { data = [] } = useQuery({ queryKey: ["notifications"], queryFn: () => api.get<Notif[]>("/api/notifications"), refetchInterval: 15000 });
  const [seen, setSeen] = useState(() => { try { return localStorage.getItem("eduinsight_seen") || ""; } catch { return ""; } });
  const unseen = data.filter((n) => n.time > seen).length;
  useEffect(() => {
    const h = (e: MouseEvent) => { if (ref.current && !ref.current.contains(e.target as Node)) setOpen(false); };
    document.addEventListener("mousedown", h); return () => document.removeEventListener("mousedown", h);
  }, []);
  const toggle = () => {
    setOpen(!open);
    if (!open && data[0]) { setSeen(data[0].time); try { localStorage.setItem("eduinsight_seen", data[0].time); } catch { /* ignore */ } }
  };
  return (
    <div className="relative" ref={ref}>
      <button className="btn-ghost relative px-2.5" onClick={toggle} aria-label="Notifications">
        <Bell className="h-4 w-4" />
        {unseen > 0 && <span className="absolute -right-1 -top-1 grid h-4 min-w-4 place-items-center rounded-full bg-violet-500 px-1 text-[10px] font-semibold text-white">{unseen}</span>}
      </button>
      {open && (
        <div className="card absolute right-0 top-11 z-40 w-80 p-2">
          <p className="px-2 pb-2 pt-1 text-xs font-semibold uppercase tracking-wide text-slate-400">Activity</p>
          {data.length === 0 && <p className="px-2 py-4 text-sm text-slate-500">No activity yet.</p>}
          <div className="max-h-96 overflow-y-auto">
            {data.map((n) => (
              <div key={n.id} className="rounded-lg px-2 py-2 hover:bg-white/[0.03]">
                <p className="flex items-center gap-2 text-sm text-slate-200">
                  <span className={clsx("h-1.5 w-1.5 rounded-full", n.status === "failed" ? "bg-red-400" : n.status === "completed" || n.status === "success" ? "bg-emerald-400" : "bg-amber-400")} />
                  {n.title}
                </p>
                {n.detail && <p className="ml-3.5 mt-0.5 line-clamp-2 text-xs text-slate-500">{n.detail}</p>}
                <p className="ml-3.5 mt-0.5 text-[11px] text-slate-600">{dt(n.time)}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

export default function Layout() {
  const { user, logout } = useAuth();
  const [mobile, setMobile] = useState(false);
  const { data: ds } = useQuery({ queryKey: ["active-dataset"], queryFn: () => api.get<ActiveDs | null>("/api/datasets/active") });

  const sidebar = (
    <nav className="flex h-full flex-col">
      <div className="flex h-16 items-center justify-between px-5"><Logo /><button className="lg:hidden" onClick={() => setMobile(false)} aria-label="Close menu"><X className="h-5 w-5 text-slate-400" /></button></div>
      <div className="flex-1 space-y-0.5 overflow-y-auto px-3 py-2">
        {NAV.map(({ to, label, icon: Icon }) => (
          <NavLink key={to} to={to} end={to === "/"} onClick={() => setMobile(false)}
            className={({ isActive }) => clsx("group flex items-center gap-3 rounded-xl px-3 py-2 text-sm transition",
              isActive ? "bg-gradient-to-r from-blue-600/20 to-violet-600/10 text-white ring-1 ring-white/10" : "text-slate-400 hover:bg-white/[0.04] hover:text-slate-100")}>
            {({ isActive }) => <><Icon className={clsx("h-4 w-4", isActive ? "text-blue-300" : "text-slate-500 group-hover:text-slate-300")} />{label}</>}
          </NavLink>
        ))}
      </div>
      <div className="m-3 rounded-xl border border-white/[0.06] bg-white/[0.02] p-3 text-xs text-slate-400">
        <p className="font-medium text-slate-300">ML PBL-II Project</p>
        <p className="mt-0.5">Unit 3 Clustering · Unit 4 HMM</p>
      </div>
    </nav>
  );

  return (
    <div className="min-h-screen bg-[radial-gradient(ellipse_at_top_right,rgba(99,102,241,0.10),transparent_50%),radial-gradient(ellipse_at_bottom_left,rgba(59,130,246,0.07),transparent_50%)]">
      <aside className="fixed inset-y-0 left-0 z-30 hidden w-64 border-r border-white/[0.06] bg-navy-900/80 backdrop-blur lg:block">{sidebar}</aside>
      {mobile && <div className="fixed inset-0 z-40 bg-black/60 lg:hidden" onClick={() => setMobile(false)}><aside className="h-full w-64 border-r border-white/[0.06] bg-navy-900" onClick={(e) => e.stopPropagation()}>{sidebar}</aside></div>}
      <div className="lg:pl-64">
        <header className="sticky top-0 z-20 flex h-16 items-center gap-3 border-b border-white/[0.06] bg-navy-950/80 px-4 backdrop-blur sm:px-6">
          <button className="btn-ghost px-2.5 lg:hidden" onClick={() => setMobile(true)} aria-label="Open menu"><Menu className="h-4 w-4" /></button>
          <div className="lg:hidden"><Logo compact /></div>
          <GlobalSearch />
          <div className="ml-auto flex items-center gap-2">
            <div className={clsx("hidden items-center gap-2 rounded-xl border px-3 py-1.5 text-xs md:flex", ds ? "border-emerald-500/20 bg-emerald-500/[0.06] text-emerald-200" : "border-amber-500/20 bg-amber-500/[0.06] text-amber-200")}>
              <Database className="h-3.5 w-3.5" />
              {ds ? <span><span className="font-medium">{ds.dataset_name}</span> · {fmtInt(ds.valid_rows)} students</span> : "No dataset loaded"}
            </div>
            <Notifications />
            <div className="flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.03] py-1 pl-1 pr-2">
              <div className="grid h-7 w-7 place-items-center rounded-lg bg-gradient-to-br from-blue-500 to-violet-600 text-xs font-semibold text-white">{user?.name.split(" ").map((p) => p[0]).slice(0, 2).join("")}</div>
              <div className="hidden leading-tight sm:block"><p className="text-xs font-medium text-slate-200">{user?.name}</p><p className="text-[10px] capitalize text-slate-500">{user?.role}</p></div>
              <button onClick={logout} className="ml-1 text-slate-400 hover:text-white" title="Log out" aria-label="Log out"><LogOut className="h-4 w-4" /></button>
            </div>
          </div>
        </header>
        <main className="mx-auto max-w-[1500px] px-4 py-6 sm:px-6 lg:px-8"><Outlet /></main>
      </div>
    </div>
  );
}
