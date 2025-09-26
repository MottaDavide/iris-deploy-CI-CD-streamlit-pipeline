import os
import json
import time
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

HOST = os.getenv("DATABRICKS_HOST", "").rstrip("/")
TOKEN = os.getenv("DATABRICKS_TOKEN")
ENDPOINT = os.getenv("DBX_ENDPOINT", "iris-prediction-api")

INVOCATIONS_URL = f"{HOST}/serving-endpoints/{ENDPOINT}/invocations"
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Content-Type": "application/json"
}

SPECIES = {0: "setosa", 1: "versicolor", 2: "virginica"}

st.set_page_config(page_title="Iris – Databricks Serving", page_icon="🌸", layout="centered")
st.title("🌸 Iris Prediction (local Streamlit → Databricks Serving)")
st.caption("La UI gira in locale; le predizioni arrivano dall'endpoint Databricks.")

with st.form("iris_form"):
    c1, c2 = st.columns(2)
    with c1:
        sepal_length = st.number_input("sepal length (cm)", 0.0, 10.0, 5.1, 0.1)
        sepal_width  = st.number_input("sepal width (cm)",  0.0, 10.0, 3.5, 0.1)
    with c2:
        petal_length = st.number_input("petal length (cm)", 0.0, 10.0, 1.4, 0.1)
        petal_width  = st.number_input("petal width (cm)",  0.0, 10.0, 0.2, 0.1)
    submit = st.form_submit_button("Predict")

def call_endpoint(row: dict):
    # Il payload deve rispettare la signature MLflow: dataframe_records è lo schema più comune
    payload = {"dataframe_records": [row]}
    t0 = time.time()
    r = requests.post(INVOCATIONS_URL, headers=HEADERS, data=json.dumps(payload), timeout=30)
    latency_ms = (time.time() - t0) * 1000
    if r.status_code != 200:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text}")
    return r.json(), latency_ms

if submit:
    # ATTENZIONE: i nomi colonna devono combaciare con quelli usati nel training
    row = {
        "sepal length (cm)": sepal_length,
        "sepal width (cm)":  sepal_width,
        "petal length (cm)": petal_length,
        "petal width (cm)":  petal_width
    }
    try:
        with st.spinner("Chiamo il modello su Databricks..."):
            out, lat = call_endpoint(row)

        # Estraggo la predizione (dipende da come è stato loggato il modello)
        pred = out.get("predictions", out.get("outputs", out))
        if isinstance(pred, list):
            pred = pred[0]

        label = SPECIES.get(int(pred), str(pred))
        st.success(f"✅ Predizione: **{label}**")
        st.caption(f"Latency: ~{lat:.0f} ms")

        with st.expander("Dettagli I/O"):
            st.code(json.dumps({"request": row}, indent=2))
            st.code(json.dumps(out, indent=2))
    except Exception as e:
        st.error(f"Errore: {e}")
        st.info("Controlla: TOKEN valido, endpoint READY, permesso 'Can Query', nomi colonne identici alla signature.")

# Info diagnostica (facoltativa)
with st.sidebar:
    st.header("Config")
    st.write("Host:", HOST or "N/D")
    st.write("Endpoint:", ENDPOINT)
    st.write("Token set:", bool(TOKEN))