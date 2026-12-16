import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { api, setUnauthorizedHandler, tokenStore } from "./api";

export interface User { id: number; name: string; email: string; role: "admin" | "faculty"; is_active: boolean; created_at?: string }

interface AuthCtx {
  user: User | null;
  loading: boolean;
  isAdmin: boolean;
  login: (email: string, password: string) => Promise<void>;
  logout: () => Promise<void>;
  refresh: () => Promise<void>;
}
const Ctx = createContext<AuthCtx>(null!);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<User | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    if (!tokenStore.get()) { setUser(null); setLoading(false); return; }
    try { setUser(await api.get<User>("/api/auth/me")); } catch { tokenStore.clear(); setUser(null); }
    setLoading(false);
  }, []);

  useEffect(() => {
    setUnauthorizedHandler(() => { tokenStore.clear(); setUser(null); });
    refresh();
  }, [refresh]);

  const login = async (email: string, password: string) => {
    const r = await api.post<{ access_token: string; user: User }>("/api/auth/login", { email, password });
    tokenStore.set(r.access_token);
    setUser(r.user);
  };
  const logout = async () => {
    try { await api.post("/api/auth/logout"); } catch { /* token may already be invalid */ }
    tokenStore.clear();
    setUser(null);
  };
  return <Ctx.Provider value={{ user, loading, isAdmin: user?.role === "admin", login, logout, refresh }}>{children}</Ctx.Provider>;
}

export const useAuth = () => useContext(Ctx);
