import { useQuery } from "@tanstack/react-query";
import { Boxes, Loader2, LogIn, ShieldCheck, UserPlus, Workflow } from "lucide-react";
import { useState } from "react";
import { Logo } from "../components/Layout";
import { ErrorBox } from "../components/ui";
import { api } from "../lib/api";
import { useAuth } from "../lib/auth";

export default function Login() {
  const { login } = useAuth();
  const [mode, setMode] = useState<"login" | "register">("login");
  const [form, setForm] = useState({ name: "", email: "", password: "" });
  const [err, setErr] = useState<unknown>(null);
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState("");
  const { data: cfg } = useQuery({ queryKey: ["auth-config"], queryFn: () => api.get<{ allow_registration: boolean }>("/api/auth/config") });

  const submit = async (e: React.FormEvent) => {
    e.preventDefault(); setErr(null); setBusy(true); setMsg("");
    try {
      if (mode === "login") await login(form.email, form.password);
      else {
        await api.post("/api/auth/register", form);
        setMsg("Account created with the Faculty role. You can sign in now."); setMode("login");
      }
    } catch (e) { setErr(e); }
    setBusy(false);
  };

  return (
    <div className="grid min-h-screen lg:grid-cols-2">
      <div className="relative hidden overflow-hidden border-r border-white/[0.06] bg-navy-900 lg:block">
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_20%_20%,rgba(59,130,246,0.25),transparent_40%),radial-gradient(circle_at_80%_70%,rgba(139,92,246,0.22),transparent_45%)]" />
        <div className="relative flex h-full flex-col justify-between p-12">
          <Logo />
          <div>
            <h1 className="max-w-lg text-4xl font-semibold leading-tight tracking-tight text-white">Understand student performance with <span className="bg-gradient-to-r from-blue-300 to-violet-300 bg-clip-text text-transparent">transparent machine learning</span>.</h1>
            <p className="mt-4 max-w-md text-slate-400">Clustering, PCA and Hidden Markov Models computed on your real dataset — every chart and metric traceable to a stored model run.</p>
            <div className="mt-8 grid max-w-md gap-3">
              {[{ i: Boxes, t: "K-Means, GMM (EM) & Ward clustering", d: "with silhouette, Davies-Bouldin, Calinski-Harabasz & ARI" },
                { i: Workflow, t: "From-scratch HMM", d: "Forward, Backward, Baum-Welch and Viterbi in NumPy" },
                { i: ShieldCheck, t: "Honest at-risk monitoring", d: "rule-based label kept separate from unsupervised models" }].map(({ i: I, t, d }) => (
                <div key={t} className="flex gap-3 rounded-xl border border-white/[0.06] bg-white/[0.03] p-3">
                  <I className="mt-0.5 h-5 w-5 text-blue-300" /><div><p className="text-sm font-medium text-slate-100">{t}</p><p className="text-xs text-slate-400">{d}</p></div>
                </div>))}
            </div>
          </div>
          <p className="text-xs text-slate-500">Machine Learning PBL-II · Student Academic Performance Analytics</p>
        </div>
      </div>
      <div className="flex items-center justify-center p-6">
        <form onSubmit={submit} className="w-full max-w-sm">
          <div className="mb-8 lg:hidden"><Logo /></div>
          <h2 className="text-2xl font-semibold text-white">{mode === "login" ? "Welcome back" : "Create a faculty account"}</h2>
          <p className="mt-1 text-sm text-slate-400">{mode === "login" ? "Sign in to EduInsight AI" : "Self-registered accounts receive the Faculty role."}</p>
          <div className="mt-6 space-y-4">
            {mode === "register" && <label className="block"><span className="label">Full name</span><input className="input" required minLength={2} value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} /></label>}
            <label className="block"><span className="label">Email</span><input className="input" type="email" required autoComplete="email" value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} /></label>
            <label className="block"><span className="label">Password</span><input className="input" type="password" required minLength={mode === "register" ? 8 : 1} autoComplete={mode === "login" ? "current-password" : "new-password"} value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} /></label>
            {err ? <ErrorBox error={err} /> : null}
            {msg && <p className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 p-3 text-sm text-emerald-200">{msg}</p>}
            <button className="btn-primary w-full py-2.5" disabled={busy}>{busy ? <Loader2 className="h-4 w-4 animate-spin" /> : mode === "login" ? <LogIn className="h-4 w-4" /> : <UserPlus className="h-4 w-4" />}{mode === "login" ? "Sign in" : "Create account"}</button>
          </div>
          {cfg?.allow_registration && (
            <p className="mt-6 text-center text-sm text-slate-400">
              {mode === "login" ? "No account?" : "Already registered?"}{" "}
              <button type="button" className="font-medium text-blue-300 hover:text-blue-200" onClick={() => { setMode(mode === "login" ? "register" : "login"); setErr(null); }}>{mode === "login" ? "Register" : "Sign in"}</button>
            </p>
          )}
        </form>
      </div>
    </div>
  );
}
