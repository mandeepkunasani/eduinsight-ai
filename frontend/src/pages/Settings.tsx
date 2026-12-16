import { useQuery, useQueryClient } from "@tanstack/react-query";
import { KeyRound, Settings as SettingsIcon, Trash2, UserPlus } from "lucide-react";
import { useState } from "react";
import { Badge, Card, PageHeader, useToast } from "../components/ui";
import { api } from "../lib/api";
import { useAuth, type User } from "../lib/auth";
import { dt } from "../lib/format";

export default function SettingsPage() {
  const { user, isAdmin } = useAuth();
  const toast = useToast();
  const qc = useQueryClient();
  const [pw, setPw] = useState({ current_password: "", new_password: "" });
  const [nu, setNu] = useState({ name: "", email: "", password: "", role: "faculty" });
  const settings = useQuery({ queryKey: ["settings"], queryFn: () => api.get<{ allow_registration: boolean }>("/api/settings") });
  const users = useQuery({ queryKey: ["users"], queryFn: () => api.get<User[]>("/api/users"), enabled: isAdmin });

  const run = async (fn: () => Promise<unknown>, ok: string) => { try { await fn(); toast(ok); qc.invalidateQueries(); } catch (e) { toast((e as Error).message, "err"); } };

  return (
    <div className="space-y-5">
      <PageHeader title="Settings" icon={SettingsIcon} sub="Account, security and user management" />
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Your account">
          <div className="space-y-1 text-sm"><p className="text-white">{user?.name}</p><p className="text-slate-400">{user?.email}</p><Badge tone={isAdmin ? "violet" : "blue"}>{user?.role}</Badge></div>
          <form className="mt-5 grid gap-3 sm:grid-cols-2" onSubmit={(e) => { e.preventDefault(); run(() => api.put("/api/auth/password", pw), "Password updated").then(() => setPw({ current_password: "", new_password: "" })); }}>
            <label><span className="label">Current password</span><input className="input" type="password" required value={pw.current_password} onChange={(e) => setPw({ ...pw, current_password: e.target.value })} /></label>
            <label><span className="label">New password (min 8)</span><input className="input" type="password" minLength={8} required value={pw.new_password} onChange={(e) => setPw({ ...pw, new_password: e.target.value })} /></label>
            <button className="btn-ghost sm:col-span-2"><KeyRound className="h-4 w-4" />Change password</button>
          </form>
        </Card>
        {isAdmin && (
          <Card title="Registration" sub="Self-registered users always receive the Faculty role">
            <label className="flex items-center gap-3 text-sm text-slate-300">
              <input type="checkbox" className="h-4 w-4 accent-blue-500" checked={!!settings.data?.allow_registration}
                onChange={(e) => run(() => api.put("/api/settings", { allow_registration: e.target.checked }), "Registration setting saved")} />
              Allow users to register from the login page
            </label>
            <form className="mt-5 grid gap-3 sm:grid-cols-2" onSubmit={(e) => { e.preventDefault(); run(() => api.post("/api/users", nu), "User created").then(() => setNu({ name: "", email: "", password: "", role: "faculty" })); }}>
              <label><span className="label">Name</span><input className="input" required minLength={2} value={nu.name} onChange={(e) => setNu({ ...nu, name: e.target.value })} /></label>
              <label><span className="label">Email</span><input className="input" type="email" required value={nu.email} onChange={(e) => setNu({ ...nu, email: e.target.value })} /></label>
              <label><span className="label">Password</span><input className="input" type="password" minLength={8} required value={nu.password} onChange={(e) => setNu({ ...nu, password: e.target.value })} /></label>
              <label><span className="label">Role</span><select className="input" value={nu.role} onChange={(e) => setNu({ ...nu, role: e.target.value })}><option value="faculty">Faculty</option><option value="admin">Admin</option></select></label>
              <button className="btn-primary sm:col-span-2"><UserPlus className="h-4 w-4" />Create user</button>
            </form>
          </Card>
        )}
      </div>
      {isAdmin && (
        <Card title="Users" pad={false}>
          <div className="overflow-x-auto"><table className="tbl">
            <thead><tr><th>Name</th><th>Email</th><th>Role</th><th>Status</th><th>Created</th><th className="text-right">Actions</th></tr></thead>
            <tbody>{users.data?.map((u) => (
              <tr key={u.id}><td className="text-slate-100">{u.name}</td><td>{u.email}</td>
                <td><select className="input w-28 py-1" value={u.role} onChange={(e) => run(() => api.put(`/api/users/${u.id}`, { role: e.target.value }), "Role updated")}><option value="faculty">faculty</option><option value="admin">admin</option></select></td>
                <td><button className="text-xs" onClick={() => run(() => api.put(`/api/users/${u.id}`, { is_active: !u.is_active }), "Status updated")}>{u.is_active ? <Badge tone="green">active</Badge> : <Badge tone="red">disabled</Badge>}</button></td>
                <td>{dt(u.created_at)}</td>
                <td className="text-right">{u.id !== user?.id && <button className="btn-danger px-2 py-1" onClick={() => confirm(`Delete ${u.email}?`) && run(() => api.del(`/api/users/${u.id}`), "User deleted")}><Trash2 className="h-3.5 w-3.5" /></button>}</td></tr>))}</tbody>
          </table></div>
        </Card>
      )}
    </div>
  );
}
