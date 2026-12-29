import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Email Spam Classifier", page_icon="📧")


@st.cache_resource
def load_model():
    return joblib.load("model.joblib")


st.title("📧 Email Spam Classifier")

if not os.path.exists("model.joblib"):
    st.error("No model found. Run `python train.py your_dataset.csv` first.")
    st.stop()

bundle = load_model()
model = bundle["pipeline"]
single, bulk, performance = st.tabs(["Check one email", "Check a CSV", "Model performance"])

with single:
    email = st.text_area("Paste the email text", height=200)
    if st.button("Classify email", type="primary"):
        if not email.strip():
            st.warning("Paste some email text first.")
        else:
            result = model.predict([email])[0]
            if result == "spam":
                st.error("This looks like spam.")
            else:
                st.success(f"Predicted: {result}")
            if hasattr(model, "predict_proba"):
                conf = model.predict_proba([email])[0].max()
                st.progress(float(conf), text=f"Confidence: {conf:.1%}")
            with st.expander("Text after NLP cleaning"):
                st.write(model.named_steps["tfidf"].preprocessor(email) or "(nothing left)")

with bulk:
    file = st.file_uploader("Upload a CSV with a 'text' column", type="csv")
    if file:
        data = pd.read_csv(file)
        if "text" not in data.columns:
            st.error("The CSV needs a column named 'text'.")
        elif data.empty:
            st.warning("The CSV has no rows.")
        else:
            data["prediction"] = model.predict(data["text"].fillna("").astype(str))
            st.dataframe(data)
            st.bar_chart(data["prediction"].value_counts())
            st.download_button("Download results", data.to_csv(index=False),
                               "predictions.csv", "text/csv")

with performance:
    st.write(f"Model in use: **{bundle['name']}**")
    a, b = st.columns(2)
    a.metric("Test accuracy", f"{bundle['accuracy']:.2%}")
    b.metric("Test F1 (macro)", f"{bundle['f1']:.2%}")
    st.subheader("Cross-validation F1 by model")
    st.bar_chart(pd.Series(bundle["cv_scores"]))
    st.subheader("Confusion matrix")
    st.dataframe(pd.DataFrame(bundle["matrix"],
                              index=[f"actual {l}" for l in bundle["labels"]],
                              columns=[f"predicted {l}" for l in bundle["labels"]]))