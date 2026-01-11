import os
import re
import tempfile
from typing import Optional, Dict, Any

import pandas as pd
import streamlit as st

from rag_core import (
    get_gemini_client,
    gemini_generate,
    load_excel_as_text,
    get_vector_store,
    reset_collection,
    index_documents,
    retrieve,
)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(page_title="Gemini Tool + RAG Chat", page_icon="💬", layout="wide")


# ============================================================
# CACHING HELPERS
# ============================================================
@st.cache_data(show_spinner=False)
def load_dataframe(excel_path: str, sheet_name):
    data = pd.read_excel(excel_path, sheet_name=sheet_name)
    if isinstance(data, dict):
        dfs = []
        for sh, d in data.items():
            d["__sheet__"] = str(sh)
            dfs.append(d)
        df = pd.concat(dfs, ignore_index=True)
    else:
        df = data.copy()

    df = df.fillna("")
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df

@st.cache_data(show_spinner=False)
def get_unique_locations(df: pd.DataFrame):
    if "location" not in df.columns:
        return []
    return sorted(df["location"].astype(str).str.strip().unique().tolist())

def save_uploaded_file(file) -> str:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx") as tmp:
        tmp.write(file.getbuffer())
        return tmp.name


# ============================================================
# SIDEBAR
# ============================================================
st.sidebar.title("⚙️ Settings")

api_key = st.sidebar.text_input("GEMINI API Key", type="password")
if api_key:
    os.environ["GEMINI_API_KEY"] = api_key

uploaded_excel = st.sidebar.file_uploader("Upload Excel (.xlsx)", type=["xlsx"])

sheet_mode = st.sidebar.selectbox("Excel sheet mode", ["First sheet", "All sheets"], index=0)
sheet_name = 0 if sheet_mode == "First sheet" else None

k = st.sidebar.slider("Top-K chunks (RAG)", 2, 10, 5)

model = st.sidebar.selectbox(
    "Gemini Model",
    ["gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"],
    index=0
)

show_sources = st.sidebar.checkbox("Show retrieved sources (RAG only)", value=True)

st.sidebar.markdown("---")
test_key_btn = st.sidebar.button("✅ Test Gemini Key")
reset_index_btn = st.sidebar.button("🧹 Reset Index")
build_index_btn = st.sidebar.button("📌 Build Index")
auto_index = st.sidebar.checkbox("Auto-build index if empty", value=True)


# ============================================================
# MAIN UI
# ============================================================
st.title("💬 Gemini RAG Chat UI (Tool + RAG)")
st.caption("✅ Tool-first Pandas analytics | ✅ Gemini for interpretation | ✅ RAG for descriptive queries")


# ============================================================
# REQUIRE EXCEL
# ============================================================
if uploaded_excel is None:
    st.info("📌 Upload an Excel file to start.")
    st.stop()

excel_path = save_uploaded_file(uploaded_excel)
st.success(f"✅ Loaded Excel: {uploaded_excel.name}")


# ============================================================
# LOAD DF
# ============================================================
df = load_dataframe(excel_path, sheet_name=sheet_name)
locations_list = get_unique_locations(df)


# ============================================================
# GEMINI CLIENT
# ============================================================
client = None
if os.getenv("GEMINI_API_KEY"):
    try:
        client = get_gemini_client()
    except Exception:
        client = None

if test_key_btn:
    if client is None:
        st.sidebar.error("❌ GEMINI_API_KEY missing or invalid.")
    else:
        out = gemini_generate(client, model, "Reply ONLY with: OK")
        if "OK" in out:
            st.sidebar.success("✅ Gemini key working")
        else:
            st.sidebar.warning(f"⚠️ Gemini response: {out}")


# ============================================================
# VECTOR DB
# ============================================================
COLLECTION_NAME = "excel_rag_dim384"
PERSIST_DIR = "chroma_store"
collection = get_vector_store(PERSIST_DIR, COLLECTION_NAME)

if "messages" not in st.session_state:
    st.session_state.messages = []


# ============================================================
# INDEX CONTROL
# ============================================================
if reset_index_btn:
    with st.spinner("Resetting index..."):
        collection = reset_collection(PERSIST_DIR, COLLECTION_NAME)
    st.success("✅ Index reset done.")

if build_index_btn:
    with st.spinner("Indexing Excel into ChromaDB (local embeddings)..."):
        docs = load_excel_as_text(excel_path, sheet_name=sheet_name)
        stats = index_documents(collection, docs)
    st.success(f"✅ Indexed {stats['docs']} rows into {stats['chunks']} chunks.")

if auto_index and collection.count() == 0:
    with st.spinner("Auto-building index..."):
        docs = load_excel_as_text(excel_path, sheet_name=sheet_name)
        stats = index_documents(collection, docs)
    st.success(f"✅ Auto-indexed {stats['docs']} rows into {stats['chunks']} chunks.")

st.info(f"📦 Vector DB chunks stored: {collection.count()}")


# ============================================================
# ROUTER
# ============================================================
def get_intent(query: str) -> str:
    q = query.lower()
    if any(x in q for x in ["recommend", "should i", "buy or rent", "suggest", "decision"]):
        return "RECOMMENDATION"
    if any(x in q for x in ["avg", "average", "mean", "median", "count", "how many", "top", "max", "min", "highest", "lowest"]):
        return "ANALYTICS"
    return "DESCRIPTIVE"


# ============================================================
# TOOL UTILITIES
# ============================================================
def to_num(series):
    return pd.to_numeric(series, errors="coerce")

def match_top_n(q: str, default=10):
    m = re.search(r"top\s*(\d+)", q.lower())
    return int(m.group(1)) if m else default

def match_bhk(q: str):
    m = re.search(r"(\d+)\s*bhk", q.lower())
    return int(m.group(1)) if m else None

def match_location(q: str) -> Optional[str]:
    ql = q.lower()
    for loc in sorted(locations_list, key=lambda x: len(str(x)), reverse=True):
        locs = str(loc).strip()
        if locs and locs.lower() in ql:
            return locs
    return None

def filter_df(location=None, bhk=None, prop_type=None):
    temp = df.copy()
    if location and "location" in temp.columns:
        temp["location"] = temp["location"].astype(str).str.strip()
        temp = temp[temp["location"].str.lower() == location.lower()]
    if bhk is not None and "bhk" in temp.columns:
        temp["bhk"] = to_num(temp["bhk"])
        temp = temp[temp["bhk"] == bhk]
    if prop_type and "property_type" in temp.columns:
        temp["property_type"] = temp["property_type"].astype(str).str.strip()
        temp = temp[temp["property_type"].str.lower() == prop_type.lower()]
    return temp


# ============================================================
# ANALYTICS TOOL
# ============================================================
def analytics_tool(query: str) -> Dict[str, Any]:
    q = query.lower().strip()
    location = match_location(query)
    bhk = match_bhk(query)
    temp = filter_df(location=location, bhk=bhk)

    # Columns
    loc_col = "location" if "location" in temp.columns else None
    price_col = "price" if "price" in temp.columns else None
    rent_col = "rent(monthly)" if "rent(monthly)" in temp.columns else ("rent" if "rent" in temp.columns else None)
    balcony_col = "balcony" if "balcony" in temp.columns else None
    prop_col = "property_type" if "property_type" in temp.columns else None

    # Balcony count
    if "balcony" in q and ("how many" in q or "count" in q):
        if not balcony_col:
            return {"error": "Column 'balcony' not found"}
        m = re.search(r"(\d+)", q)
        if not m:
            return {"error": "Example: 'how many houses have 1 balcony'"}
        n = int(m.group(1))
        temp[balcony_col] = to_num(temp[balcony_col])
        return {"type": "value", "title": f"Houses with balcony={n}", "value": int((temp[balcony_col] == n).sum())}

    # Count by location
    if ("count" in q or "how many" in q or "number of" in q) and ("by location" in q or "location wise" in q):
        if not loc_col:
            return {"error": "Column 'location' not found"}
        t = temp.groupby(loc_col).size().sort_values(ascending=False).reset_index(name="count")
        return {"type": "table", "title": "Count by Location (Top 15)", "table": t.head(15)}

    # Count by property type
    if ("count" in q or "how many" in q) and ("property" in q and "type" in q):
        if not prop_col:
            return {"error": "Column 'property_type' not found"}
        t = temp.groupby(prop_col).size().sort_values(ascending=False).reset_index(name="count")
        return {"type": "table", "title": "Count by Property Type", "table": t}

    # Price analytics
    if "price" in q:
        if not price_col:
            return {"error": "Column 'price' not found"}
        temp[price_col] = to_num(temp[price_col])
        temp2 = temp.dropna(subset=[price_col])

        if ("avg" in q or "average" in q or "mean" in q) and ("by location" in q or "location wise" in q):
            if not loc_col:
                return {"error": "Column 'location' not found"}
            t = temp2.groupby(loc_col)[price_col].mean().sort_values(ascending=False).reset_index().rename(columns={price_col: "avg_price"})
            return {"type": "table", "title": "Average Price by Location (Top 15)", "table": t.head(15)}

        if ("avg" in q or "average" in q) and location:
            val = float(temp2[price_col].mean())
            return {"type": "value", "title": f"Average Price in {location}", "value": val}

        if "top" in q and "location" in q and ("avg" in q or "average" in q):
            if not loc_col:
                return {"error": "Column 'location' not found"}
            topn = match_top_n(q, 10)
            t = temp2.groupby(loc_col)[price_col].mean().sort_values(ascending=False).reset_index().rename(columns={price_col: "avg_price"})
            return {"type": "table", "title": f"Top {topn} Locations by Avg Price", "table": t.head(topn)}

        if "median" in q:
            return {"type": "value", "title": "Median Price", "value": float(temp2[price_col].median())}
        if "min" in q or "minimum" in q:
            return {"type": "value", "title": "Minimum Price", "value": float(temp2[price_col].min())}
        if "max" in q or "maximum" in q or "highest" in q:
            return {"type": "value", "title": "Maximum Price", "value": float(temp2[price_col].max())}

    # Rent analytics
    if "rent" in q:
        if not rent_col:
            return {"error": "Rent column not found (expected rent(monthly) or rent)"}
        temp[rent_col] = to_num(temp[rent_col])
        temp2 = temp.dropna(subset=[rent_col])

        if ("avg" in q or "average" in q or "mean" in q) and ("by location" in q or "location wise" in q):
            if not loc_col:
                return {"error": "Column 'location' not found"}
            t = temp2.groupby(loc_col)[rent_col].mean().sort_values(ascending=False).reset_index().rename(columns={rent_col: "avg_rent"})
            return {"type": "table", "title": "Average Rent by Location (Top 15)", "table": t.head(15)}

        if ("avg" in q or "average" in q) and location:
            val = float(temp2[rent_col].mean())
            return {"type": "value", "title": f"Average Rent in {location}", "value": val}

    # default total rows
    if "rows" in q or "total rows" in q:
        return {"type": "value", "title": "Total Rows (filtered)", "value": int(len(temp))}

    return {"error": "Could not understand analytics query."}


# ============================================================
# RECOMMENDATION TOOL: BUY VS RENT (NO GEMINI NEEDED)
# ============================================================
def recommend_buy_or_rent(query: str) -> Dict[str, Any]:
    location = match_location(query)
    if not location:
        return {"error": "Please mention a location (example: Electronic City / Whitefield / JP Nagar)."}

    if "location" not in df.columns:
        return {"error": "Column 'location' not found in dataset"}

    temp = filter_df(location=location)

    # columns in your excel might differ slightly; handle common names
    decision_col = None
    for cand in ["total decision", "decision", "final decision"]:
        if cand in temp.columns:
            decision_col = cand
            break

    if not decision_col:
        # we can still do heuristic using buy vs rent cost columns if exist
        return {
            "type": "recommendation",
            "location": location,
            "final_decision": "UNKNOWN",
            "total_records": len(temp),
            "rent_votes": 0,
            "buy_votes": 0,
            "note": "Decision column not found. Add 'Total decision' column for best accuracy."
        }

    temp[decision_col] = temp[decision_col].astype(str).str.upper().str.strip()

    rent_votes = int((temp[decision_col] == "RENT").sum())
    buy_votes = int((temp[decision_col] == "BUY").sum())
    total = len(temp)

    final_decision = "RENT" if rent_votes >= buy_votes else "BUY"

    return {
        "type": "recommendation",
        "location": location,
        "final_decision": final_decision,
        "total_records": total,
        "rent_votes": rent_votes,
        "buy_votes": buy_votes
    }


def fallback_recommendation_text(r: Dict[str, Any]) -> str:
    return f"""
### ✅ Recommendation for **{r.get("location","(location)") }**
**Suggested Decision:** **{r.get("final_decision","UNKNOWN")}**

**Based on dataset records:**
- Total records analyzed: **{r.get("total_records",0)}**
- RENT votes: **{r.get("rent_votes",0)}**
- BUY votes: **{r.get("buy_votes",0)}**

📌 Gemini detailed explanation not available (quota issue).  
"""


# ============================================================
# RENDER HISTORY
# ============================================================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("table") is not None:
            st.dataframe(msg["table"], use_container_width=True)


# ============================================================
# CHAT
# ============================================================
query = st.chat_input("Ask: avg price by location / recommend buy or rent in Electronic City / insights...")

if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    intent = get_intent(query)

    with st.chat_message("assistant"):

        # =========================
        # ANALYTICS MODE
        # =========================
        if intent == "ANALYTICS":
            result = analytics_tool(query)

            if "error" in result:
                st.error(result["error"])
                st.session_state.messages.append({"role": "assistant", "content": f"❌ {result['error']}"})
                st.stop()

            if result["type"] == "value":
                val = result["value"]
                title = result["title"]

                if isinstance(val, float):
                    ans = f"✅ **{title}: ₹{val:,.2f}**"
                else:
                    ans = f"✅ **{title}: {val}**"

                st.markdown(ans)
                st.session_state.messages.append({"role": "assistant", "content": ans})
                st.stop()

            if result["type"] == "table":
                table = result["table"]
                st.subheader(result["title"])
                st.dataframe(table, use_container_width=True)

                # chart
                numeric_cols = [c for c in table.columns if table[c].dtype != "object"]
                if numeric_cols:
                    y = numeric_cols[0]
                    x = table.columns[0]
                    try:
                        st.bar_chart(table.set_index(x)[y])
                    except Exception:
                        pass

                # download
                csv = table.to_csv(index=False).encode("utf-8")
                st.download_button("⬇️ Download CSV", csv, "results.csv", "text/csv")

                # Gemini explanation
                if client is not None:
                    prompt = f"""
You are a data analyst.
Explain this table in 5-7 bullet points.
Be short and to the point.

TABLE:
{table.head(12).to_string(index=False)}
"""
                    explanation = gemini_generate(client, model, prompt)
                    st.markdown(explanation)
                    st.session_state.messages.append({"role": "assistant", "content": explanation, "table": table})
                else:
                    st.session_state.messages.append({"role": "assistant", "content": "✅ Results computed (Gemini key missing).", "table": table})
                st.stop()

        # =========================
        # RECOMMENDATION MODE
        # =========================
        if intent == "RECOMMENDATION":
            rec = recommend_buy_or_rent(query)
            if "error" in rec:
                st.error(rec["error"])
                st.session_state.messages.append({"role": "assistant", "content": f"❌ {rec['error']}"})
                st.stop()

            # Gemini format friendly answer (if possible)
            if client is not None:
                prompt = f"""
You are a real estate assistant.
Make a user-friendly recommendation in maximum 8 lines.

Data:
{rec}

Format:
Recommendation: BUY/RENT
Reasons: 3 bullets
Note: 1 short caution
"""
                ans = gemini_generate(client, model, prompt)

                # quota fallback
                if "quota exceeded" in ans.lower() or "resource_exhausted" in ans.lower():
                    ans = fallback_recommendation_text(rec)
            else:
                ans = fallback_recommendation_text(rec)

            st.markdown(ans)
            st.session_state.messages.append({"role": "assistant", "content": ans})
            st.stop()

        # =========================
        # DESCRIPTIVE MODE (RAG)
        # =========================
        if collection.count() == 0:
            st.error("⚠️ Vector index empty. Click Build Index.")
            st.stop()

        hits = retrieve(collection, query, k=k)
        context = "\n\n---\n\n".join([h["text"] for h in hits])

        prompt = f"""
You are a helpful assistant.
Answer using only the context.
If context is insufficient, say so.

Answer in maximum 10 lines. Be very direct.

CONTEXT:
{context}

QUESTION:
{query}
"""

        if client is None:
            ans = "⚠️ Gemini key missing; cannot generate final answer (RAG retrieval works)."
        else:
            ans = gemini_generate(client, model, prompt)

        st.markdown(ans)

        if show_sources:
            with st.expander("📌 Retrieved Sources"):
                for i, s in enumerate(hits, 1):
                    st.markdown(f"**Source {i}** (distance `{s['distance']:.4f}`)")
                    st.write(s["text"])

        st.session_state.messages.append({"role": "assistant", "content": ans})
