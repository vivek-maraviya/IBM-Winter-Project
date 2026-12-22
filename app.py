"""Student Performance Prediction System - Streamlit app.
Run:  streamlit run app.py
"""
import pandas as pd, streamlit as st, plotly.express as px
from train_model import train, get_importance, FEATURES

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓", layout="wide")

@st.cache_resource
def load():
    return train()

df, models, results, best, Xte, yte = load()
model = models[best]

st.title("🎓 Student Performance Prediction System")
st.caption("Predicts a student's final score from study habits and past performance using Machine Learning.")

tab1, tab2, tab3 = st.tabs(["🔮 Predict", "📊 Data Insights", "🤖 Model Performance"])

with tab1:
    st.subheader("Enter student details")
    c1, c2 = st.columns(2)
    with c1:
        study = st.slider("Study hours per day", 0.0, 12.0, 5.0, 0.5)
        attend = st.slider("Attendance (%)", 30, 100, 80)
        prev = st.slider("Previous exam score", 0, 100, 65)
        assign = st.slider("Assignment score", 0, 100, 75)
    with c2:
        sleep = st.slider("Sleep hours per night", 3.0, 10.0, 7.0, 0.5)
        tutor = st.radio("Takes tutoring?", ["No", "Yes"], horizontal=True)
        extra = st.radio("Extracurricular activities?", ["No", "Yes"], horizontal=True)
    if st.button("Predict Performance", type="primary"):
        row = pd.DataFrame([[study, attend, prev, sleep, assign,
                             int(tutor == "Yes"), int(extra == "Yes")]], columns=FEATURES)
        score = float(max(0, min(100, model.predict(row)[0])))
        m1, m2 = st.columns(2)
        m1.metric("Predicted Final Score", f"{score:.1f} / 100")
        if score >= 50:
            m2.success("Result: PASS ✅")
        else:
            m2.error("Result: AT RISK of failing ⚠️")
        st.progress(int(score))
        tips = []
        if study < 4: tips.append("Increase daily study time to at least 4-5 hours.")
        if attend < 75: tips.append("Improve attendance, aim for 80%+.")
        if sleep < 6: tips.append("Get 7-8 hours of sleep for better focus.")
        if assign < 60: tips.append("Submit assignments regularly and aim for higher scores.")
        st.markdown("**Suggestions:**")
        for t in tips or ["Great habits, keep it up!"]:
            st.write("• " + t)

with tab2:
    st.subheader("Dataset overview")
    st.dataframe(df.head(20), width='stretch')
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(df, x="final_score", color="result", nbins=30, title="Final score distribution"), width='stretch')
    b.plotly_chart(px.scatter(df, x="study_hours_per_day", y="final_score", color="result", title="Study hours vs final score"), width='stretch')
    st.plotly_chart(px.imshow(df.drop(columns="result").corr().round(2), text_auto=True, title="Correlation heatmap"), width='stretch')

with tab3:
    st.subheader("Model comparison")
    st.dataframe(pd.DataFrame(results).T.round(3), width='stretch')
    st.info(f"Best model: **{best}**")
    imp = get_importance(model, Xte, yte).reset_index()
    imp.columns = ["feature", "importance"]
    st.plotly_chart(px.bar(imp.sort_values("importance"), x="importance", y="feature", orientation="h", title="Feature importance"), width='stretch')
