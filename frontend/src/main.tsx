import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import React from "react";
import ReactDOM from "react-dom/client";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import Layout from "./components/Layout";
import { Loading, ToastProvider } from "./components/ui";
import "./index.css";
import { AuthProvider, useAuth } from "./lib/auth";
import Algorithms from "./pages/Algorithms";
import AtRisk from "./pages/AtRisk";
import Clustering from "./pages/Clustering";
import Comparison from "./pages/Comparison";
import Analytics from "./pages/DataAnalytics";
import Datasets from "./pages/Datasets";
import HMM from "./pages/HMM";
import Login from "./pages/Login";
import Overview from "./pages/Overview";
import Profiles from "./pages/Profiles";
import Reports from "./pages/Reports";
import SettingsPage from "./pages/Settings";
import StudentProfile from "./pages/StudentProfile";
import Students from "./pages/Students";

const qc = new QueryClient({ defaultOptions: { queries: { staleTime: 30_000, retry: (n, e: any) => n < 1 && e?.status >= 500, refetchOnWindowFocus: false } } });

function Protected() {
  const { user, loading } = useAuth();
  if (loading) return <Loading label="Restoring session…" />;
  if (!user) return <Navigate to="/login" replace />;
  return <Layout />;
}

function PublicOnly({ children }: { children: React.ReactNode }) {
  const { user, loading } = useAuth();
  if (loading) return <Loading />;
  return user ? <Navigate to="/" replace /> : <>{children}</>;
}

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={qc}>
      <AuthProvider>
        <ToastProvider>
          <BrowserRouter>
            <Routes>
              <Route path="/login" element={<PublicOnly><Login /></PublicOnly>} />
              <Route element={<Protected />}>
                <Route index element={<Overview />} />
                <Route path="students" element={<Students />} />
                <Route path="students/:id" element={<StudentProfile />} />
                <Route path="datasets" element={<Datasets />} />
                <Route path="analytics" element={<Analytics />} />
                <Route path="clustering" element={<Clustering />} />
                <Route path="hmm" element={<HMM />} />
                <Route path="at-risk" element={<AtRisk />} />
                <Route path="profiles" element={<Profiles />} />
                <Route path="comparison" element={<Comparison />} />
                <Route path="algorithms" element={<Algorithms />} />
                <Route path="reports" element={<Reports />} />
                <Route path="settings" element={<SettingsPage />} />
                <Route path="*" element={<Navigate to="/" replace />} />
              </Route>
            </Routes>
          </BrowserRouter>
        </ToastProvider>
      </AuthProvider>
    </QueryClientProvider>
  </React.StrictMode>,
);
