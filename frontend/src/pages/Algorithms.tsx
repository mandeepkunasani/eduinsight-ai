import { useQuery } from "@tanstack/react-query";
import { BookOpen } from "lucide-react";
import type { ReactNode } from "react";
import { Card, Note, PageHeader } from "../components/ui";
import { api } from "../lib/api";
import { dt, fmt } from "../lib/format";

function Params({ run }: { run: any }) {
  if (!run) return <p className="text-xs text-slate-500">Not run yet on the active dataset — parameters appear here after the first run.</p>;
  return (
    <div className="mt-3 rounded-xl border border-white/[0.06] bg-navy-900/60 p-3">
      <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-slate-500">Parameters used · run #{run.id} · {dt(run.completed_at)}</p>
      <div className="flex flex-wrap gap-x-5 gap-y-1 font-mono text-xs text-slate-300">{Object.entries(run.configuration).map(([k, v]) => <span key={k}>{k} = <span className="text-blue-300">{String(v)}</span></span>)}</div>
    </div>
  );
}

function Algo({ title, unit, children, run, formula }: { title: string; unit: string; children: ReactNode; run: any; formula?: string }) {
  return (
    <Card title={<span className="flex items-center gap-2">{title}<span className="badge bg-violet-500/15 text-violet-300">{unit}</span></span>}>
      <div className="space-y-2 text-sm leading-relaxed text-slate-300">{children}</div>
      {formula && <pre className="mt-3 overflow-x-auto rounded-xl bg-black/30 p-3 font-mono text-xs text-slate-200">{formula}</pre>}
      <Params run={run} />
    </Card>
  );
}

export default function Algorithms() {
  const cl = useQuery({ queryKey: ["clustering-results"], queryFn: () => api.get<any>("/api/models/clustering/results"), retry: false });
  const pca = useQuery({ queryKey: ["pca-results"], queryFn: () => api.get<any>("/api/models/pca/results"), retry: false });
  const hmm = useQuery({ queryKey: ["hmm-results"], queryFn: () => api.get<any>("/api/models/hmm/results"), retry: false });
  const h = hmm.data?.metrics;
  return (
    <div className="space-y-5">
      <PageHeader title="Algorithm Details" icon={BookOpen} sub="How each algorithm works and the exact parameters of the latest run" />
      <Card title="Preprocessing pipeline">
        <ol className="list-decimal space-y-1 pl-5 text-sm text-slate-300">
          <li>Read the CSV with pandas; map headers (e.g. “Attendance (%)” → attendance).</li>
          <li>Drop exact duplicate rows and repeated Student_IDs; treat non-numeric, negative or &gt;100 scores as missing.</li>
          <li>Model inputs: Attendance, Assignments_Avg, Quizzes_Avg, Midterm_Score, Projects_Score, Participation_Score. <b>Excluded:</b> Final_Score, Total_Score, Grade, Student_ID, names, email.</li>
          <li>Impute missing inputs with the column median, then standardise: z = (x − μ) / σ. The fitted medians, μ and σ are stored with the dataset and reused by every run.</li>
        </ol>
      </Card>
      <div className="grid gap-4 xl:grid-cols-2">
        <Algo title="K-Means" unit="Unit 3" run={cl.data?.kmeans} formula={"minimise  Σ_k Σ_{x∈C_k} ‖x − μ_k‖²\nrepeat: assign x → argmin_k ‖x − μ_k‖ ;  μ_k ← mean(C_k)"}>
          <p>Partitions students into K groups by alternating nearest-centroid assignment and centroid updates (Lloyd’s algorithm, k-means++ initialisation, best of n_init starts).</p>
          <p>The elbow curve plots inertia (within-cluster sum of squares) for a range of K; silhouette, Davies-Bouldin and Calinski-Harabasz scores evaluate separation.</p>
        </Algo>
        <Algo title="Gaussian Mixture Model (EM)" unit="Unit 3" run={cl.data?.gmm} formula={"p(x) = Σ_k π_k 𝒩(x | μ_k, Σ_k)\nE-step: r_ik = π_k 𝒩(x_i|μ_k,Σ_k) / Σ_j π_j 𝒩(x_i|μ_j,Σ_j)\nM-step: π_k = Σ_i r_ik / n ;  μ_k = Σ_i r_ik x_i / Σ_i r_ik ;  Σ_k = weighted covariance"}>
          <p>A soft-clustering model: each student gets a posterior probability for every component. EM alternates computing responsibilities (E-step) and re-estimating weights, means and covariances (M-step) until the log-likelihood lower bound stops improving.</p>
          <p>BIC = k·ln n − 2 ln L and AIC = 2k − 2 ln L compare component counts while penalising parameters.</p>
        </Algo>
        <Algo title="Agglomerative clustering (Ward)" unit="Unit 3" run={cl.data?.hierarchical} formula={"start: every student is a cluster\nmerge A,B minimising  Δ(A,B) = |A||B|/(|A|+|B|) · ‖μ_A − μ_B‖²\ncut the dendrogram at n_clusters"}>
          <p>Bottom-up hierarchical clustering with Euclidean distance. Ward linkage merges the pair of clusters that least increases total within-cluster variance. Because memory grows with n², it runs on a random subsample.</p>
        </Algo>
        <Algo title="Principal Component Analysis" unit="Unit 3" run={pca.data} formula={"C = (1/n) Zᵀ Z    (Z = standardised data)\nC v_j = λ_j v_j ;  explained_j = λ_j / Σ λ\nprojection: PC = Z V"}>
          <p>Finds orthogonal directions of maximum variance. Used here for the scree plot and to draw students in two dimensions; clustering itself runs on all six standardised features.</p>
          {pca.data?.metrics && <p className="text-xs text-slate-400">Latest result: PC1 {fmt(pca.data.metrics.explained_variance_ratio[0] * 100)}%, PC2 {fmt(pca.data.metrics.explained_variance_ratio[1] * 100)}% of variance.</p>}
        </Algo>
      </div>
      <Card title="Hidden Markov Model" sub="Unit 4 · implemented from scratch in NumPy (backend/app/ml/hmm.py) and verified against brute-force enumeration in tests">
        <div className="grid gap-4 lg:grid-cols-2">
          <div className="space-y-2 text-sm text-slate-300">
            <p><b>Observations.</b> Each student’s six inputs, in the assumed order Attendance → Assignments → Quizzes → Midterm → Projects → Participation, are mapped to Low / Medium / High by tertiles of the training split. This gives one sequence of length 6 per student.</p>
            <p><b>Model λ = (π, A, B).</b> N hidden states; π initial probabilities, A transition matrix, B categorical emission matrix shared by all stages. States are relabelled so S0 has the lowest expected emission level.</p>
            <p><b>Forward.</b> Scaled recursion; scaling constants cₜ avoid underflow and give log P(O|λ) = Σ log cₜ.</p>
            <p><b>Backward.</b> β recursion scaled by the same cₜ, combined with α to get posteriors γ and ξ.</p>
            <p><b>Baum-Welch.</b> EM: E-step = forward-backward; M-step re-estimates π, A, B from expected counts. Several random restarts; the best training log-likelihood wins. Stops when the per-sequence gain falls below the tolerance.</p>
            <p><b>Viterbi.</b> Dynamic programming in log space with back-pointers → most likely state path per student.</p>
            <p><b>Baselines.</b> i.i.d. categorical model and observed first-order Markov chain, both Laplace-smoothed, scored on held-out sequences.</p>
          </div>
          <pre className="overflow-x-auto rounded-xl bg-black/30 p-3 font-mono text-xs leading-relaxed text-slate-200">{`Forward    α₁(i) = π_i B_i(o₁)
           α_t(j) = [Σ_i α_{t−1}(i) A_ij] B_j(o_t);  c_t = Σ_j α_t(j);  α̂_t = α_t / c_t
           log P(O|λ) = Σ_t log c_t
Backward   β_T(i) = 1
           β_t(i) = Σ_j A_ij B_j(o_{t+1}) β_{t+1}(j) / c_{t+1}
Posterior  γ_t(i) = α̂_t(i) β̂_t(i)
           ξ_t(i,j) = α̂_t(i) A_ij B_j(o_{t+1}) β̂_{t+1}(j) / c_{t+1}
M-step     π_i = E[γ_1(i)]
           A_ij = Σ_t ξ_t(i,j) / Σ_{t<T} γ_t(i)
           B_i(k) = Σ_{t: o_t=k} γ_t(i) / Σ_t γ_t(i)
Viterbi    δ_t(j) = max_i [δ_{t−1}(i) + log A_ij] + log B_j(o_t)
           ψ_t(j) = argmax_i [...];  backtrack from argmax δ_T`}</pre>
        </div>
        <Params run={hmm.data} />
        {h && <p className="mt-2 text-xs text-slate-400">Latest: {h.n_states} states, {h.converged ? "converged" : "not converged"} in {h.n_iter} iterations, training LL {fmt(h.training_log_likelihood, 1)}; highest held-out likelihood: {h.best_heldout_model}.</p>}
      </Card>
      <Card title="Project limitations">
        <div className="space-y-2">
          <Note tone="warn">The dataset is synthetic; patterns may not reflect real institutions.</Note>
          <Note tone="warn">HMM assessment order is assumed, not based on timestamps.</Note>
          <Note tone="warn">Tertile discretisation loses numerical detail.</Note>
          <Note tone="warn">Hierarchical clustering uses a subsample for computational efficiency.</Note>
          <Note tone="warn">Clusters and hidden states are not automatically reliable academic risk predictions.</Note>
        </div>
      </Card>
    </div>
  );
}
