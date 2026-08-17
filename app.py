import streamlit as st
import json
import os
import matplotlib.pyplot as plt
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
import requests
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Anchor every data/asset path to this file's own directory, not the
# process's current working directory - otherwise the dashboard only works
# when launched from inside the project folder (e.g. after `cd`), and
# silently fails to find storage/data/assets when run via an absolute path
# from anywhere else.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Same backend-agnostic config as notebooks/agent_graph.ipynb's tool_llm,
# so the dashboard's live query uses whatever LLM_BACKEND is actually
# configured in .env instead of a hardcoded local Ollama call.
LLM_BACKEND      = os.getenv("LLM_BACKEND", "openai_compatible")
LLM_MODEL        = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")
OLLAMA_HOST      = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OPENAI_BASE_URL  = os.getenv("OPENAI_BASE_URL", "https://api.groq.com/openai/v1")
OPENAI_API_KEY   = os.getenv("OPENAI_API_KEY", "not-needed")


def _strip_thinking(text):
    """Reasoning models wrap chain-of-thought in <think> tags ahead of the
    real answer - drop it so the dashboard doesn't display raw reasoning."""
    if "</think>" in text:
        return text.split("</think>", 1)[-1].strip()
    return text


def call_llm(prompt, temperature=0.3):
    if LLM_BACKEND == "ollama":
        r = requests.post(
            f"{OLLAMA_HOST}/api/chat",
            json={"model": LLM_MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "stream": False, "options": {"temperature": temperature}},
            timeout=300,
        )
        r.raise_for_status()
        return _strip_thinking(r.json()["message"]["content"])

    r = requests.post(
        f"{OPENAI_BASE_URL}/chat/completions",
        headers={"Authorization": f"Bearer {OPENAI_API_KEY}"},
        json={"model": LLM_MODEL,
              "messages": [{"role": "user", "content": prompt}],
              "temperature": temperature, "max_tokens": 2048},
        timeout=300,
    )
    r.raise_for_status()
    return _strip_thinking(r.json()["choices"][0]["message"]["content"])


@st.cache_resource
def load_models():
    chroma_client = chromadb.PersistentClient(path=os.path.join(BASE_DIR, "storage/chromadb"))
    collection = chroma_client.get_collection("lufthansa_intelligence")
    model = SentenceTransformer(
        "paraphrase-multilingual-MiniLM-L12-v2",
        token=os.getenv("HF_TOKEN")
    )
    return collection, model

live_collection, live_model = load_models()



# Cosine distance cutoff for "is this question even about Lufthansa".
# Calibrated against this collection: on-topic questions (risks, CEO
# strategy, financials) land the closest document at 0.28-0.43. Off-topic
# ones (Tesla, pizza recipes, football) never get closer than ~0.67, even
# though ChromaDB always returns its top-5 "closest" matches regardless of
# whether anything is actually close. Without this gate, an unrelated
# question still reaches the LLM with 5 loosely-related documents, and the
# model will confidently stitch a "Lufthansa angle" out of them instead of
# admitting the question isn't covered.
RELEVANCE_DISTANCE_CUTOFF = 0.55


def live_search_and_recommend(question):
    # Step 1: Retrieve - semantic search in ChromaDB
    query_embedding = live_model.encode([question]).tolist()
    results = live_collection.query(
        query_embeddings=query_embedding, n_results=5,
        include=["metadatas", "documents", "distances"],
    )

    distances = results["distances"][0]
    metadatas = results["metadatas"][0]

    if not distances or min(distances) > RELEVANCE_DISTANCE_CUTOFF:
        return (
            "That doesn't look related to Lufthansa or anything in this "
            "knowledge base, so I'm not going to guess. Try asking about "
            "Lufthansa's risks, opportunities, market trends, financials, "
            "or operations instead.",
            [],
        )

    docs_text = ""
    for metadata, text in zip(metadatas, results["documents"][0]):
        docs_text += f"- {metadata['title']}: {text}\n\n"

    # Step 2: Generate - send retrieved docs to LLM
    prompt = f"""You are a strategic analyst for Lufthansa Group.

Question: {question}

Relevant documents (some may be in German, respond in English):
{docs_text}

Provide a clear, evidence-based answer with a specific recommendation.
Only use what's actually in the documents above - if they don't really
answer the question, say so plainly instead of guessing or padding the
answer with unsupported claims."""

    answer = call_llm(prompt)

    return answer, metadatas
# ── Lufthansa Brand Styling ──────────────────────────
# ── Lufthansa Brand Styling ──────────────────────────
st.markdown("""
<style>
    .stApp {
        background-color: #0A1A4F !important;
    }

    h1, h2, h3, h4, p, span, label, .stMarkdown, .stCaption {
        color: #FFFFFF !important;
    }

    .stButton button {
        background-color: #F8CB1D; /* The specific yellow color from your picture */
        color: #0A1A4F !important;
        border: none;
        border-radius: 4px;
        font-weight: 600;
    }

    .stButton button:hover {
        background-color: #FFC600;
        color: #0A1A4F !important;
    }

    .stTextInput input {
        border: 1px solid #FFFFFF;
        color: #0A1A4F !important;
        background-color: #FFFFFF !important;
    }

    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }

    [data-testid="stMetricLabel"] {
        color: #FFFFFF !important;
    }

    .stExpander {
        border: 1px solid #FFFFFF;
        background-color: #142a66;
    }

    [data-testid="stExpander"] summary p {
        color: #FFFFFF !important;
    }

    hr {
        border-color: #FFFFFF;
    }
</style>
""", unsafe_allow_html=True)
# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    # page_title="Lufthansa Strategic Intelligence",
    page_icon="✈️",
    layout="wide"
)

# ── Title ──────────────────────────
st.title("✈️ Lufthansa Group — Executive Intelligence Dashboard")
st.markdown("AI-powered strategic intelligence for executive decision-making")

st.image(os.path.join(BASE_DIR, "assets/lufthansaannounces1_1776846116 (1).jpg"), width="stretch")

st.divider()
# ── Load all data ─────────────────────────────────────────────
@st.cache_data
def load_data():
    import chromadb
    chroma_client = chromadb.PersistentClient(path=os.path.join(BASE_DIR, "storage/chromadb"))
    collection = chroma_client.get_collection("lufthansa_intelligence")
    data = collection.get()

    documents = []
    for i in range(len(data["ids"])):
        documents.append({
            "title": data["metadatas"][i]["title"],
            "summary": data["documents"][i],
            "category": data["metadatas"][i]["category"],
            "source": data["metadatas"][i]["source"],
            "date": data["metadatas"][i]["date"]
        })

    with open(os.path.join(BASE_DIR, "data/intelligence_results.json")) as f:
        intelligence = json.load(f)
    with open(os.path.join(BASE_DIR, "data/sentiment_results.json")) as f:
        sentiment = json.load(f)
    with open(os.path.join(BASE_DIR, "data/evidence_based_recommendations.json")) as f:
        recommendations = json.load(f)
    with open(os.path.join(BASE_DIR, "data/ceo_recommendation.txt")) as f:
        ceo_briefing = f.read()
    return documents, intelligence, sentiment, recommendations, ceo_briefing

documents, intelligence, sentiment, recommendations, ceo_briefing = load_data()


# ── Section 1: Company Overview ───────────────────────────────
st.header("📊 Company Overview")

sources = list(set(d["source"] for d in documents))

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Company", "Lufthansa AG")
col2.metric("Industry", "Aviation")
col3.metric("Documents Collected", len(documents))
col4.metric("Data Sources", len(sources))
col5.metric("Last Updated", datetime.now().strftime("%Y-%m-%d"))
st.divider()

# ── Section 2: Market Intelligence ───────────────────────────
st.header("Market Intelligence")

tab1, tab2, tab3 = st.tabs(["Recent News", "Competitor Activity", "Company Announcements"])

with tab1:
    news_docs = [d for d in documents if d["category"] == "news"][:10]
    for doc in news_docs:
        st.markdown(f"**{doc['title']}**")
        st.caption(f"{doc['source']} — {doc['date']}")
        st.write(doc["summary"][:200])
        st.divider()

with tab2:
    market_docs = [d for d in documents if d["category"] == "market"][:10]
    for doc in market_docs:
        st.markdown(f"**{doc['title']}**")
        st.caption(f"{doc['source']} — {doc['date']}")
        st.write(doc["summary"][:200])
        st.divider()

with tab3:
    company_docs = [d for d in documents if d["category"] == "company"][:10]
    for doc in company_docs:
        st.markdown(f"**{doc['title']}**")
        st.caption(f"{doc['source']} — {doc['date']}")
        st.write(doc["summary"][:200])
        st.divider()

st.divider()

# ── Section 3: Opportunity Monitor ───────────────────────────
st.header("Opportunity Monitor")

for opp in intelligence["opportunities"]:
    with st.expander(f"🟢 {opp['title']} — Impact: {opp['impact']}"):
        st.write(opp["description"])
        st.caption(f"Evidence: {opp['evidence']}")
        st.caption(f"Confidence: {opp['confidence_score']}/10")

st.divider()

# ── Section 4: Risk Monitor ───────────────────────────────────
st.header("Risk Monitor")

for risk in intelligence["risks"]:
    with st.expander(f"🔴 {risk['title']} — Severity: {risk['severity']}"):
        st.write(risk["description"])
        st.caption(f"Evidence: {risk['evidence']}")
        st.caption(f"Confidence: {risk['confidence_score']}/10")

st.divider()

# ── Section 5: Sentiment Analysis ────────────────────────────
# ── Section 5: Sentiment Analysis ────────────────────────────
st.header("Sentiment Analysis")

col1, col2 = st.columns(2)

with col1:
    st.subheader("News vs Public Sentiment")
    plt.style.use("dark_background")
    labels = ["Positive", "Negative", "Neutral"]
    news_vals = [sentiment["news_sentiment"][l.lower()] for l in labels]
    public_vals = [sentiment["public_sentiment"][l.lower()] for l in labels]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    x = range(len(labels))
    ax.bar([i - 0.2 for i in x], news_vals, width=0.4, label="News", color="#4FC3F7")
    ax.bar([i + 0.2 for i in x], public_vals, width=0.4, label="Public", color="#FFA726")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.legend(frameon=False)
    ax.set_title("Sentiment Comparison", fontsize=13, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig)

with col2:
    st.subheader("Sentiment Trends by Month")
    trends = sentiment["sentiment_trends"]
    sorted_months = sorted(trends.keys())
    pos = [trends[m]["positive"] for m in sorted_months]
    neg = [trends[m]["negative"] for m in sorted_months]
    neu = [trends[m]["neutral"] for m in sorted_months]

    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    ax2.plot(sorted_months, pos, label="Positive", color="#66BB6A", linewidth=2)
    ax2.plot(sorted_months, neg, label="Negative", color="#EF5350", linewidth=2)
    ax2.plot(sorted_months, neu, label="Neutral", color="#BDBDBD", linewidth=2)
    step = max(1, len(sorted_months)//6)
    ax2.set_xticks(range(0, len(sorted_months), step))
    ax2.set_xticklabels(sorted_months[::step], rotation=45)
    ax2.legend(frameon=False)
    ax2.set_title("Sentiment Trend", fontsize=13, fontweight="bold")
    ax2.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig2)

st.subheader("Overall Sentiment Share")

total_pos = sum(trends[m]["positive"] for m in trends)
total_neg = sum(trends[m]["negative"] for m in trends)
total_neu = sum(trends[m]["neutral"] for m in trends)

df_pie = pd.DataFrame({
    "Sentiment": ["Positive", "Neutral", "Negative"],
    "Count": [total_pos, total_neu, total_neg]
})

fig_pie = px.pie(
    df_pie, values="Count", names="Sentiment", hole=0.5,
    color="Sentiment",
    color_discrete_map={"Positive": "#2ECC71", "Neutral": "#95A5A6", "Negative": "#E74C3C"}
)
fig_pie.update_traces(textposition='inside', textinfo='percent+label')
fig_pie.update_layout(showlegend=False, margin=dict(l=20, r=20, t=20, b=20))
st.plotly_chart(fig_pie, width="stretch")

st.divider()

# ── Section 6: Strategic Recommendations ─────────────────────
st.header("Strategic Recommendations")

for i, rec in enumerate(recommendations["recommendations"], 1):
    with st.expander(f"Recommendation {i}: {rec['recommendation'][:80]}"):
        st.write(f"**Recommendation:** {rec['recommendation']}")
        st.write("**Supporting Evidence:**")
        for ev in rec["supporting_evidence"]:
            st.write(f"  - {ev}")
        st.write("**Expected Impact:**")
        for k, v in rec["expected_impact"].items():
            st.write(f"  - {k.replace('_', ' ').title()}: {v}")
        st.write("**Risk Assessment:**")
        for k, v in rec["risk_assessment"].items():
            st.write(f"  - {k.replace('_', ' ').title()}: {v}")

st.divider()

# ── Section 7: CEO Briefing ───────────────────────────────────
st.header("CEO Briefing")
st.info("AI-generated executive summary based on live intelligence analysis")
st.write(ceo_briefing)
st.divider()
st.header("🔍 Live Strategic Query")
st.markdown("Ask the Strategic Intelligence Agent a question — it will retrieve relevant documents live and generate a fresh, evidence-based answer.")

user_question = st.text_input("Ask a question (e.g. 'What are Lufthansa's biggest risks right now?')")

if st.button("Ask Me"):
    if user_question:
        with st.spinner("Retrieving relevant documents and generating analysis..."):
            answer, evidence = live_search_and_recommend(user_question)

        st.subheader("Answer")
        st.write(answer)

        if evidence:
            st.subheader("Evidence Used")
            for doc in evidence:
                st.caption(f"- {doc['title']} ({doc['source']})")
    else:
        st.warning("Please type a question first.")

st.divider()
