"""Generate a TEST-ONLY CSV with the same 21-column layout as student_data.csv.

This file exists only so the automated tests can exercise the pipeline without the
real Kaggle file. It is never loaded by the application itself; demos and reports
must use the real student_data.csv uploaded through the Dataset Management page.

Usage: python tests/make_test_fixture.py tests/fixtures/test_students.csv [n_rows]
"""
import sys

import numpy as np
import pandas as pd


def make(n: int = 10000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ability = rng.normal(0, 1, n)
    engagement = 0.6 * ability + 0.8 * rng.normal(0, 1, n)

    def score(base, sd, w_a, w_e, lo=0, hi=100):
        return np.clip(base + w_a * ability + w_e * engagement + rng.normal(0, sd, n), lo, hi).round(2)

    df = pd.DataFrame({
        "Student_ID": [f"S{1000 + i}" for i in range(n)],
        "First_Name": rng.choice(["Ali", "Sara", "Omar", "Maria", "Liam", "Emma", "Ahmed", "John", "Aisha", "Priya"], n),
        "Last_Name": rng.choice(["Khan", "Smith", "Brown", "Patel", "Garcia", "Lee", "Kumar", "Jones", "Ali", "Rao"], n),
        "Gender": rng.choice(["Male", "Female"], n),
        "Age": rng.integers(18, 25, n),
        "Department": rng.choice(["CS", "Engineering", "Business", "Mathematics"], n, p=[.35, .3, .2, .15]),
        "Attendance (%)": score(75, 8, 6, 8, 40, 100),
        "Midterm_Score": score(68, 10, 12, 3),
        "Final_Score": score(66, 10, 13, 3),
        "Assignments_Avg": score(72, 9, 8, 6),
        "Quizzes_Avg": score(70, 10, 9, 4),
        "Participation_Score": score(5, 1.8, 0.8, 1.6, 0, 10),
        "Projects_Score": score(74, 10, 9, 4),
    })
    df["Email"] = [f"student{i}@university.test" for i in range(n)]
    df["Total_Score"] = (0.1 * df["Attendance (%)"] + .15 * df["Assignments_Avg"] + .1 * df["Quizzes_Avg"]
                         + .15 * df["Midterm_Score"] + .3 * df["Final_Score"] + .15 * df["Projects_Score"]
                         + .5 * df["Participation_Score"]).round(2)
    df["Grade"] = pd.cut(df["Total_Score"], [-1, 50, 60, 70, 80, 200], labels=["F", "D", "C", "B", "A"]).astype(str)
    df["Study_Hours_per_Week"] = np.clip(10 + 3 * engagement + rng.normal(0, 4, n), 0, 40).round(1)
    df["Extracurricular_Activities"] = rng.choice(["Yes", "No"], n)
    df["Internet_Access_at_Home"] = rng.choice(["Yes", "No"], n, p=[.85, .15])
    df["Parent_Education_Level"] = rng.choice(["High School", "Bachelor's", "Master's", "PhD", None], n)
    df["Family_Income_Level"] = rng.choice(["Low", "Medium", "High"], n)
    # inject data-quality issues the importer must handle
    df.loc[rng.choice(n, 300, replace=False), "Attendance (%)"] = np.nan
    df.loc[rng.choice(n, 250, replace=False), "Assignments_Avg"] = np.nan
    df = df.astype({"Quizzes_Avg": object})
    df.loc[5, "Quizzes_Avg"] = "absent"
    df = pd.concat([df, df.iloc[[10, 11]]], ignore_index=True)  # exact duplicates
    cols = ["Student_ID", "First_Name", "Last_Name", "Email", "Gender", "Age", "Department", "Attendance (%)",
            "Midterm_Score", "Final_Score", "Assignments_Avg", "Quizzes_Avg", "Participation_Score", "Projects_Score",
            "Total_Score", "Grade", "Study_Hours_per_Week", "Extracurricular_Activities", "Internet_Access_at_Home",
            "Parent_Education_Level", "Family_Income_Level"]
    return df[cols]


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures/test_students.csv"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
    make(n).to_csv(out, index=False)
    print("wrote", out)
