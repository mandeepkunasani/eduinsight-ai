import clsx from "clsx";
import { AlertTriangle, CheckCircle2, ChevronLeft, ChevronRight, Database, Info, Loader2, X } from "lucide-react";
import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import { Link } from "react-router-dom";
import { useAuth } from "../lib/auth";

export function Card({ title, sub, actions, children, className, pad = true }: {
  title?: ReactNode; sub?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; pad?: boolean;
}) {
  return (
    <section className={clsx("card fade-in", className)}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-3 px-5 pt-4">
          <div>
            {title && <h3 className="card-title">{title}</h3>}
            {sub && <p className="card-sub mt-0.5">{sub}</p>}
          </div>
          {actions && <div className="flex items-center gap-2">{actions}</div>}
        </header>
      )}
      <div className={clsx(pad && "card-pad", title && pad && "pt-3")}>{children}</div>
    </section>
  );
}

export function PageHeader({ title, sub, icon: Icon, actions }: { title: string; sub?: ReactNode; icon?: React.ElementType; actions?: ReactNode }) {
  return (
    <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
      <div className="flex items-center gap-3">
        {Icon && <div className="grid h-10 w-10 place-items-center rounded-xl bg-gradient-to-br from-blue-500/20 to-violet-500/20 ring-1 ring-white/10"><Icon className="h-5 w-5 text-blue-300" /></div>}
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-white sm:text-2xl">{title}</h1>
          {sub && <p className="mt-0.5 text-sm text-slate-400">{sub}</p>}
        </div>
      </div>
      {actions && <div className="flex flex-wrap items-center gap-2">{actions}</div>}
    </div>
  );
}

export function Kpi({ label, value, hint, icon: Icon, tone = "blue" }: { label: string; value: ReactNode; hint?: ReactNode; icon?: React.ElementType; tone?: "blue" | "violet" | "teal" | "amber" | "red" }) {
  const tones = { blue: "text-blue-300 bg-blue-500/10", violet: "text-violet-300 bg-violet-500/10", teal: "text-teal-300 bg-teal-500/10", amber: "text-amber-300 bg-amber-500/10", red: "text-red-300 bg-red-500/10" };
  return (
    <div className="card card-pad fade-in transition hover:-translate-y-0.5 hover:border-white/10">
      <div className="flex items-start justify-between">
        <p className="text-xs font-medium text-slate-400">{label}</p>
        {Icon && <span className={clsx("grid h-8 w-8 place-items-center rounded-lg", tones[tone])}><Icon className="h-4 w-4" /></span>}
      </div>
      <p className="num mt-2 text-2xl font-semibold text-white">{value}</p>
      {hint && <p className="mt-1 text-xs text-slate-500">{hint}</p>}
    </div>
  );
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return <div className="flex items-center justify-center gap-2 py-16 text-sm text-slate-400"><Loader2 className="h-4 w-4 animate-spin" />{label}</div>;
}

export function ErrorBox({ error }: { error: unknown }) {
  const msg = error instanceof Error ? error.message : String(error);
  return <div className="flex items-start gap-2 rounded-xl border border-red-500/30 bg-red-500/10 p-3 text-sm text-red-200"><AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />{msg}</div>;
}

export function Empty({ icon: Icon = Info, title, children, action }: { icon?: React.ElementType; title: string; children?: ReactNode; action?: ReactNode }) {
  return (
    <div className="flex flex-col items-center justify-center px-6 py-14 text-center">
      <div className="mb-3 grid h-12 w-12 place-items-center rounded-2xl bg-white/[0.04] ring-1 ring-white/10"><Icon className="h-6 w-6 text-slate-400" /></div>
      <p className="font-medium text-slate-200">{title}</p>
      {children && <div className="mt-1 max-w-md text-sm text-slate-400">{children}</div>}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

/** Shown when an endpoint answers 409 because no dataset has been uploaded yet. */
export function NoDataset() {
  const { isAdmin } = useAuth();
  return (
    <div className="card"><Empty icon={Database} title="No dataset loaded yet"
      action={isAdmin ? <Link to="/datasets" className="btn-primary">Upload student_data.csv</Link> : undefined}>
      {isAdmin ? "Upload the student CSV to populate every dashboard." : "Ask an administrator to upload the student dataset."}
    </Empty></div>
  );
}

export function isNoDataset(e: unknown) {
  return e instanceof Error && /No dataset loaded/i.test(e.message);
}

export function Badge({ children, tone = "slate" }: { children: ReactNode; tone?: "slate" | "blue" | "violet" | "green" | "red" | "amber" }) {
  const t = { slate: "bg-white/[0.06] text-slate-300", blue: "bg-blue-500/15 text-blue-300", violet: "bg-violet-500/15 text-violet-300", green: "bg-emerald-500/15 text-emerald-300", red: "bg-red-500/15 text-red-300", amber: "bg-amber-500/15 text-amber-300" };
  return <span className={clsx("badge", t[tone])}>{children}</span>;
}

export function ClusterChip({ id, color }: { id: number | null | undefined; color: string }) {
  if (id === null || id === undefined) return <span className="text-slate-600">—</span>;
  return <span className="badge bg-white/[0.05] text-slate-200"><span className="h-2 w-2 rounded-full" style={{ background: color }} />{id}</span>;
}

export function Pagination({ page, pages, total, onPage }: { page: number; pages: number; total: number; onPage: (p: number) => void }) {
  return (
    <div className="flex items-center justify-between gap-3 border-t border-white/[0.06] px-4 py-3 text-xs text-slate-400">
      <span>{total.toLocaleString()} records · page {page} of {pages}</span>
      <div className="flex gap-1">
        <button className="btn-ghost px-2 py-1" disabled={page <= 1} onClick={() => onPage(page - 1)} aria-label="Previous page"><ChevronLeft className="h-4 w-4" /></button>
        <button className="btn-ghost px-2 py-1" disabled={page >= pages} onClick={() => onPage(page + 1)} aria-label="Next page"><ChevronRight className="h-4 w-4" /></button>
      </div>
    </div>
  );
}

export function Tabs<T extends string>({ tabs, value, onChange }: { tabs: { id: T; label: string }[]; value: T; onChange: (v: T) => void }) {
  return (
    <div className="inline-flex flex-wrap gap-1 rounded-xl border border-white/[0.06] bg-navy-900/60 p-1">
      {tabs.map((t) => <button key={t.id} className={clsx("tab", value === t.id && "tab-active")} onClick={() => onChange(t.id)}>{t.label}</button>)}
    </div>
  );
}

export function Modal({ open, title, onClose, children, footer }: { open: boolean; title: string; onClose: () => void; children: ReactNode; footer?: ReactNode }) {
  if (!open) return null;
  return (
    <div className="fixed inset-0 z-50 grid place-items-center bg-black/60 p-4 backdrop-blur-sm" onClick={onClose}>
      <div className="card w-full max-w-lg fade-in" onClick={(e) => e.stopPropagation()}>
        <div className="flex items-center justify-between border-b border-white/[0.06] px-5 py-3">
          <h3 className="font-semibold text-white">{title}</h3>
          <button onClick={onClose} className="text-slate-400 hover:text-white" aria-label="Close"><X className="h-4 w-4" /></button>
        </div>
        <div className="max-h-[70vh] overflow-y-auto p-5">{children}</div>
        {footer && <div className="flex justify-end gap-2 border-t border-white/[0.06] px-5 py-3">{footer}</div>}
      </div>
    </div>
  );
}

export function Note({ children, tone = "info" }: { children: ReactNode; tone?: "info" | "warn" }) {
  return (
    <div className={clsx("flex items-start gap-2 rounded-xl border p-3 text-xs leading-relaxed",
      tone === "warn" ? "border-amber-500/25 bg-amber-500/[0.07] text-amber-100/90" : "border-blue-500/20 bg-blue-500/[0.06] text-slate-300")}>
      {tone === "warn" ? <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-300" /> : <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-blue-300" />}
      <div>{children}</div>
    </div>
  );
}

export function ChartTip({ active, payload, label, digits = 2, labelFmt }: any) {
  if (!active || !payload?.length) return null;
  return (
    <div className="rounded-xl border border-white/10 bg-navy-900/95 px-3 py-2 text-xs shadow-xl">
      {label !== undefined && <p className="mb-1 font-medium text-slate-200">{labelFmt ? labelFmt(label) : label}</p>}
      {payload.map((p: any) => (
        <p key={p.dataKey + p.name} className="flex items-center gap-2 text-slate-300">
          <span className="h-2 w-2 rounded-full" style={{ background: p.color || p.fill || p.payload?.fill }} />
          <span>{p.name}:</span>
          <span className="num text-white">{typeof p.value === "number" ? p.value.toLocaleString(undefined, { maximumFractionDigits: digits }) : p.value}</span>
        </p>
      ))}
    </div>
  );
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-slate-400">
      {items.map((i) => <span key={i.label} className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-sm" style={{ background: i.color }} />{i.label}</span>)}
    </div>
  );
}

/** Probability heatmap (values 0..1) with numbers in each cell. */
export function Heatmap({ rows, cols, data, hue = "blue", digits = 3, min = 0, max = 1, diverging = false }: {
  rows: string[]; cols: string[]; data: (number | null)[][]; hue?: "blue" | "violet"; digits?: number; min?: number; max?: number; diverging?: boolean;
}) {
  const color = (v: number | null) => {
    if (v === null || v === undefined) return "transparent";
    if (diverging) {
      const a = Math.min(1, Math.abs(v));
      return v >= 0 ? `rgba(57,135,229,${0.12 + a * 0.78})` : `rgba(217,89,38,${0.12 + a * 0.78})`;
    }
    const a = (v - min) / (max - min || 1);
    return hue === "blue" ? `rgba(57,135,229,${0.08 + a * 0.85})` : `rgba(144,133,233,${0.08 + a * 0.85})`;
  };
  return (
    <div className="overflow-x-auto">
      <table className="w-full border-separate border-spacing-1 text-xs">
        <thead><tr><th />{cols.map((c) => <th key={c} className="px-2 py-1 text-center font-medium text-slate-400">{c}</th>)}</tr></thead>
        <tbody>
          {rows.map((r, i) => (
            <tr key={r}>
              <th className="whitespace-nowrap pr-2 text-right font-medium text-slate-400">{r}</th>
              {cols.map((c, j) => {
                const v = data[i]?.[j];
                return <td key={c} title={`${r} → ${c}: ${v}`} className="num h-11 min-w-[56px] rounded-lg text-center text-slate-50" style={{ background: color(v) }}>{v === null || v === undefined ? "—" : v.toFixed(digits)}</td>;
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

// --------------------------------------------------------------- toasts
type Toast = { id: number; msg: string; tone: "ok" | "err" };
const ToastCtx = createContext<(msg: string, tone?: "ok" | "err") => void>(() => {});
export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<Toast[]>([]);
  const push = useCallback((msg: string, tone: "ok" | "err" = "ok") => {
    const id = Date.now() + Math.random();
    setItems((x) => [...x, { id, msg, tone }]);
    setTimeout(() => setItems((x) => x.filter((t) => t.id !== id)), 5000);
  }, []);
  return (
    <ToastCtx.Provider value={push}>
      {children}
      <div className="fixed bottom-4 right-4 z-[60] flex w-80 flex-col gap-2">
        {items.map((t) => (
          <div key={t.id} className={clsx("card flex items-start gap-2 p-3 text-sm fade-in", t.tone === "err" ? "border-red-500/30" : "border-emerald-500/30")}>
            {t.tone === "err" ? <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-300" /> : <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-emerald-300" />}
            <span className="text-slate-200">{t.msg}</span>
          </div>
        ))}
      </div>
    </ToastCtx.Provider>
  );
}
export const useToast = () => useContext(ToastCtx);
