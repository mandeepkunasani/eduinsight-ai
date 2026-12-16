import { useQuery, useQueryClient } from "@tanstack/react-query";
import { CheckCircle2, Loader2, Play, XCircle } from "lucide-react";
import { useEffect, useState, type ReactNode } from "react";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";
import { dt } from "../lib/format";
import { Badge, useToast } from "./ui";

export interface Run {
  id: number; algorithm: string; status: "queued" | "running" | "completed" | "failed"; progress: number; message: string;
  error: string | null; configuration: Record<string, unknown>; created_at: string; completed_at: string | null; stale: boolean;
  metrics?: any;
}

/** Polls a run until it finishes, then invalidates cached results so pages refresh. */
export function useRunProgress(runId: number | null, onDone?: (r: Run) => void) {
  const qc = useQueryClient();
  const q = useQuery({
    queryKey: ["run", runId],
    queryFn: () => api.get<Run>(`/api/models/runs/${runId}`),
    enabled: runId !== null,
    refetchInterval: (query) => (query.state.data && ["completed", "failed"].includes(query.state.data.status) ? false : 900),
  });
  useEffect(() => {
    if (q.data && ["completed", "failed"].includes(q.data.status)) {
      qc.invalidateQueries({ predicate: (k) => k.queryKey[0] !== "run" });
      onDone?.(q.data);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [q.data?.status]);
  return q.data;
}

export function RunPanel({ title, endpoint, body, children, lastRun, disabled }: {
  title: string; endpoint: string; body: Record<string, unknown>; children?: ReactNode; lastRun?: Run | null; disabled?: boolean;
}) {
  const { isAdmin } = useAuth();
  const toast = useToast();
  const [runId, setRunId] = useState<number | null>(null);
  const [starting, setStarting] = useState(false);
  const run = useRunProgress(runId, (r) => {
    if (r.status === "completed") toast(`${title} completed`);
    else toast(`${title} failed: ${r.error}`, "err");
  });
  const active = run && ["queued", "running"].includes(run.status);

  const start = async () => {
    setStarting(true);
    try { const r = await api.post<Run>(endpoint, body); setRunId(r.id); }
    catch (e) { toast((e as Error).message, "err"); }
    setStarting(false);
  };

  return (
    <div className="card card-pad">
      <div className="flex flex-wrap items-end gap-4">
        <div className="flex flex-wrap items-end gap-3">{children}</div>
        <div className="ml-auto flex items-center gap-3">
          {lastRun && !active && (
            <div className="text-right text-xs text-slate-400">
              <div>Last run #{lastRun.id} · {dt(lastRun.completed_at)}</div>
              {lastRun.stale && <Badge tone="amber">records edited since this run</Badge>}
            </div>
          )}
          {isAdmin ? (
            <button className="btn-primary" disabled={starting || !!active || disabled} onClick={start}>
              {starting || active ? <Loader2 className="h-4 w-4 animate-spin" /> : <Play className="h-4 w-4" />}
              {lastRun ? "Re-run" : "Run"} {title}
            </button>
          ) : <Badge>View only · admins run models</Badge>}
        </div>
      </div>
      {run && (
        <div className="mt-4">
          <div className="mb-1.5 flex items-center justify-between text-xs">
            <span className="flex items-center gap-1.5 text-slate-300">
              {run.status === "completed" ? <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" /> : run.status === "failed" ? <XCircle className="h-3.5 w-3.5 text-red-400" /> : <Loader2 className="h-3.5 w-3.5 animate-spin text-blue-300" />}
              Run #{run.id}: {run.status === "failed" ? run.error : run.message}
            </span>
            <span className="num text-slate-400">{run.progress}%</span>
          </div>
          <div className="h-1.5 overflow-hidden rounded-full bg-white/[0.06]">
            <div className={`h-full rounded-full transition-all duration-500 ${run.status === "failed" ? "bg-red-500" : "bg-gradient-to-r from-blue-500 to-violet-500"}`} style={{ width: `${run.progress}%` }} />
          </div>
        </div>
      )}
    </div>
  );
}

export function NumField({ label, value, onChange, min, max, step = 1, w = "w-28" }: { label: string; value: number; onChange: (v: number) => void; min?: number; max?: number; step?: number; w?: string }) {
  return (
    <label className={w}>
      <span className="label">{label}</span>
      <input type="number" className="input num" value={value} min={min} max={max} step={step}
        onChange={(e) => onChange(e.target.value === "" ? NaN : Number(e.target.value))} />
    </label>
  );
}
