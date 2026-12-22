"""Generates student_performance.csv (synthetic, realistic dataset)."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42)
n = 1000
study = np.clip(rng.normal(5, 2.2, n), 0, 12).round(1)
attend = np.clip(rng.normal(80, 12, n), 30, 100).round(0)
prev = np.clip(rng.normal(65, 14, n), 20, 100).round(0)
sleep = np.clip(rng.normal(7, 1.2, n), 3, 10).round(1)
assign = np.clip(rng.normal(75, 15, n), 20, 100).round(0)
tutor = rng.integers(0, 2, n)
extra = rng.integers(0, 2, n)
score = (0.35*prev + 3.0*study + 0.25*attend + 1.5*sleep + 0.15*assign
         + 3*tutor - 1*extra + rng.normal(0, 4, n) - 30)
final = np.clip(score, 0, 100).round(1)
df = pd.DataFrame({"study_hours_per_day": study, "attendance_percent": attend,
    "previous_exam_score": prev, "sleep_hours": sleep, "assignment_score": assign,
    "tutoring": tutor, "extracurricular": extra, "final_score": final})
df["result"] = np.where(df.final_score >= 50, "Pass", "Fail")
df.to_csv("student_performance.csv", index=False)
print(df.shape, df.result.value_counts().to_dict())
