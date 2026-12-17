# EduInsight AI
**Student Academic Performance Prediction and At-Risk Student Classification Using Machine Learning**
ML PBL-II project — Unit 3 (K-Means, GMM/EM, Ward, PCA, cluster evaluation) and Unit 4 (HMM: Forward, Backward, Baum-Welch, Viterbi).

React + TypeScript + Tailwind + Recharts frontend · FastAPI + SQLAlchemy + Alembic backend · PostgreSQL · scikit-learn / SciPy / NumPy (HMM written from scratch).

## Live demo

| | |
|---|---|
| App | https://eduinsight-mandeep.netlify.app |
| API | https://eduinsight-api-4gzo.onrender.com (docs at `/docs`) |
| Demo login | admin@eduinsight.ai / Admin@12345 |

Hosted on free tiers (Netlify + Render + Neon). The API sleeps when idle, so the first request after a break can take about a minute.

## Folder structure
```
backend/
  app/
    main.py            FastAPI app, logging, error handlers, admin seeding
    config.py          env settings (DATABASE_URL, SECRET_KEY, ...)
    models.py          ORM tables      schemas.py  request validation
    security.py        bcrypt + JWT    deps.py     auth / role guards
    routers/           auth, users, datasets, students, analytics, models_ml, reports
    ml/preprocessing.py  header mapping, cleaning, median imputation, StandardScaler
    ml/clustering.py     K-Means, GMM, Ward, PCA, metrics, cluster profiles
    ml/hmm.py            categorical HMM: forward, backward, Baum-Welch, Viterbi, baselines
    services/          dataset import, background model runs, report generation (PDF/CSV/Excel)
  alembic/             migrations (0001_initial_schema)
  tests/test_hmm.py    HMM checked against brute-force enumeration
  tests/e2e_workflow.py  full workflow check against a running API
frontend/src/
  pages/               Overview, Students, StudentProfile, Datasets, DataAnalytics, Clustering, HMM,
                       AtRisk, Profiles, Comparison, Algorithms, Reports, Settings, Login
  components/          Layout (sidebar/topbar), RunPanel (run + progress), ClusterViews, ui
  lib/                 api client, auth context, formatting/palette
```

## Run locally
Prerequisites: Python 3.11+, Node 18+, PostgreSQL 14+.

```bash
# 1. database
createuser -P edu            # password: edu  (or use your own and edit .env)
createdb -O edu eduinsight

# 2. backend
cd backend
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # edit DATABASE_URL / SECRET_KEY / ADMIN_*
alembic upgrade head
uvicorn app.main:app --reload --port 8000               # API docs: http://localhost:8000/docs

# 3. frontend (new terminal)
cd frontend
npm install
npm run dev                                              # http://localhost:5173 (proxies /api to :8000)
```
Log in with `ADMIN_EMAIL` / `ADMIN_PASSWORD` from `.env` (default `admin@eduinsight.ai` / `Admin@12345` — change it).

## Demo workflow
1. **Dataset Management** → upload `student_data.csv` (validated, cleaned, stored in PostgreSQL).
2. **Clustering Analysis** → run PCA, K-Means, GMM, Ward (progress bar shows live status; results are stored, not recomputed on page load).
3. **HMM Analysis** → train (Baum-Welch), inspect π / A / B, Viterbi sequences, the Forward-Backward explorer, and the held-out baseline comparison.
4. **Student Profiles / At-Risk Analysis / Model Comparison / Algorithm Details**.
5. **Reports** → 8 report types × PDF / Excel / CSV.

Shortcut: `POST /api/models/run-all` (admin) runs PCA → K-Means → GMM → Ward → HMM with defaults.

## Key design decisions
- **Model inputs** are only: Attendance (%), Assignments_Avg, Quizzes_Avg, Midterm_Score, Projects_Score, Participation_Score. Final_Score, Total_Score, Grade, IDs, names and email are never model inputs.
- **At-risk** = `Final_Score < 50`, used only for post-hoc interpretation.
- Headers are matched case/space/symbol-insensitively; unknown columns are kept in `students.extra` (JSONB) and shown in profiles/analytics.
- Cleaning: exact duplicates and repeated Student_IDs removed; non-numeric / negative / >100 scores → missing; missing inputs imputed with the column median (stored as NULL in the DB). Fitted medians and scaler are stored with the dataset and refitted automatically if records are edited.
- Clusters are renumbered by mean standardised score (0 = lowest standing) so ids are comparable across models; metrics are unaffected.
- HMM: tertile cut-points from the 80 % training split; 20 % held out for comparison with an i.i.d. baseline and an observed first-order Markov baseline. The page reports whichever model actually scores highest.
- Editing/deleting students marks existing model runs as **stale**.
- Reports are stored in the database (survive redeploys on ephemeral hosts).

## Roles
| | Admin | Faculty |
|---|---|---|
| Upload/replace/delete datasets, edit/delete students, run models, manage users, toggle registration | ✓ | – |
| View students, analytics, clustering, HMM, at-risk; generate & download reports | ✓ | ✓ |
Self-registration (off by default, toggled in Settings) creates Faculty accounts. Logout revokes the JWT server-side.

## Tests
```bash
cd backend
pytest tests/test_hmm.py                       # forward/backward/Viterbi vs brute force, EM monotonicity
python tests/e2e_workflow.py /path/to/student_data.csv   # full API workflow (API must be running)
```
`tests/make_test_fixture.py` generates a schema-matching CSV **for automated tests only**; the app never loads it. Use the real `student_data.csv` for demos.

## Deployment
- **Database**: Supabase → Project settings → Database → connection string (URI). `postgres://…` URLs are accepted.
- **Backend (Render)**: `render.yaml` included. Set `DATABASE_URL`, `SECRET_KEY`, `ADMIN_EMAIL`, `ADMIN_PASSWORD`, `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`. Start command runs `alembic upgrade head` first. Railway: same env vars, same start command.
- **Frontend (Vercel)**: root `frontend`, build `npm run build`, output `dist`, env `VITE_API_URL=https://<your-api>.onrender.com`. `vercel.json` handles SPA routing.
Never put database credentials in the frontend; only `VITE_API_URL` is exposed to the browser.

## Limitations (also shown in the app and every report)
- The dataset is synthetic.
- HMM assessment order is assumed, not based on timestamps.
- Tertile discretisation loses numerical detail.
- Hierarchical clustering uses a subsample (default 3,000) for efficiency; only sampled students get a Ward label.
- Clusters and hidden states are not automatically reliable academic risk predictions.
