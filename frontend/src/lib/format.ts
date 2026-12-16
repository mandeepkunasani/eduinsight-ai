export const FEATURES = [
  { key: "attendance", label: "Attendance (%)", short: "Attendance" },
  { key: "assignments_avg", label: "Assignments_Avg", short: "Assignments" },
  { key: "quizzes_avg", label: "Quizzes_Avg", short: "Quizzes" },
  { key: "midterm_score", label: "Midterm_Score", short: "Midterm" },
  { key: "projects_score", label: "Projects_Score", short: "Projects" },
  { key: "participation_score", label: "Participation_Score", short: "Participation" },
] as const;
export type FeatureKey = (typeof FEATURES)[number]["key"];

/** Categorical palette (dark-surface steps), assigned in fixed order: cluster 0 = slot 1, … */
export const SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#0ca30c", "#9085e9", "#e66767", "#64748b", "#0ea5e9", "#a855f7", "#f97316", "#14b8a6", "#eab308", "#ec4899"];
export const RISK = "#e66767";
export const SAFE = "#3987e5";
export const seriesColor = (i: number) => SERIES[i % SERIES.length];

export const fmt = (v: number | null | undefined, d = 1) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toLocaleString(undefined, { minimumFractionDigits: d, maximumFractionDigits: d });
export const fmtInt = (v: number | null | undefined) => (v === null || v === undefined ? "—" : Math.round(v).toLocaleString());
export const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined ? "—" : `${(v * 100).toFixed(d)}%`);
export const dt = (s?: string | null) => (s ? new Date(s).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" }) : "—");
export const ALGO_LABEL: Record<string, string> = { kmeans: "K-Means", gmm: "GMM", hierarchical: "Ward", pca: "PCA", hmm: "HMM" };
export const SYMBOL_COLOR: Record<string, string> = { Low: "#e66767", Medium: "#c98500", High: "#199e70" };
/** HMM hidden states get their own fixed order so they are never confused with cluster colours. */
export const STATE_COLORS = ["#d55181", "#199e70", "#c98500", "#9085e9", "#0ea5e9", "#64748b", "#a855f7", "#14b8a6"];
export const stateColor = (i: number) => STATE_COLORS[i % STATE_COLORS.length];
