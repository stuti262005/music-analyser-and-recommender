import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
import plotly.express as px
import plotly.graph_objects as go
from difflib import get_close_matches
import os
import io

# ------------------ Performance Helpers ------------------
def get_sample(df, n=3000):
    if len(df) > n:
        return df.sample(n, random_state=42)
    return df

@st.cache_resource
def cached_kmeans(df, features, n_clusters):
    return run_clustering(df, features, n_clusters)

@st.cache_resource
def cached_recommender(df, feature_cols):
    return build_recommender(df, feature_cols)

# ------------------ Page Config ------------------
st.set_page_config(page_title="Spotify Recommender", layout="wide", page_icon="🎵")

st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Circular+Std&family=Montserrat:wght@400;600;700;900&family=Inter:wght@300;400;500&display=swap');

    /* ── Base ── */
    .stApp { background-color: #0a0a0a; color: #FFFFFF; }
    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
    .block-container { padding: 2rem 3rem; max-width: 1400px; }

    /* ── Animated gradient hero bar ── */
    .hero-bar {
        background: linear-gradient(135deg, #1DB954 0%, #158a3e 40%, #0d5c2a 100%);
        border-radius: 20px;
        padding: 2.5rem 3rem;
        margin-bottom: 2rem;
        position: relative;
        overflow: hidden;
        box-shadow: 0 8px 40px rgba(29,185,84,0.3);
    }
    .hero-bar::before {
        content: '';
        position: absolute;
        top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle, rgba(255,255,255,0.05) 0%, transparent 60%);
        animation: pulse 4s ease-in-out infinite;
    }
    @keyframes pulse { 0%,100%{transform:scale(1);} 50%{transform:scale(1.05);} }

    .hero-title {
        font-family: 'Montserrat', sans-serif;
        font-size: 2.8rem;
        font-weight: 900;
        color: #fff;
        letter-spacing: -1px;
        margin: 0;
        text-shadow: 0 2px 20px rgba(0,0,0,0.3);
    }
    .hero-sub {
        font-size: 1rem;
        color: rgba(255,255,255,0.75);
        margin-top: 0.4rem;
        font-weight: 300;
        letter-spacing: 0.5px;
    }

    /* ── Stat cards ── */
    .stat-row { display: flex; gap: 1rem; margin: 1.5rem 0; flex-wrap: wrap; }
    .stat-card {
        background: linear-gradient(145deg, #1a1a1a, #141414);
        border: 1px solid #282828;
        border-radius: 14px;
        padding: 1.2rem 1.8rem;
        flex: 1; min-width: 140px;
        transition: transform 0.2s, border-color 0.2s;
    }
    .stat-card:hover { transform: translateY(-3px); border-color: #1DB954; }
    .stat-num {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.9rem; font-weight: 800;
        color: #1DB954;
    }
    .stat-label { font-size: 0.75rem; color: #888; text-transform: uppercase; letter-spacing: 1px; margin-top: 2px; }

    /* ── Section headers ── */
    .section-header {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.3rem; font-weight: 700;
        color: #fff;
        border-left: 4px solid #1DB954;
        padding-left: 1rem;
        margin: 2rem 0 1rem;
    }

    /* ── Cards ── */
    .info-card {
        background: #181818;
        border-radius: 14px;
        padding: 1.5rem;
        border: 1px solid #282828;
        margin-bottom: 1rem;
        transition: border-color 0.2s;
    }
    .info-card:hover { border-color: #1DB954; }

    /* ── Feature pill badges ── */
    .feature-pills { display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 0.8rem 0; }
    .pill {
        background: rgba(29,185,84,0.12);
        border: 1px solid rgba(29,185,84,0.3);
        color: #1DB954;
        border-radius: 50px;
        padding: 0.25rem 0.9rem;
        font-size: 0.78rem;
        font-weight: 500;
        letter-spacing: 0.3px;
    }

    /* ── Song result card ── */
    .song-card {
        background: linear-gradient(135deg, #1a1a1a, #161616);
        border: 1px solid #282828;
        border-radius: 12px;
        padding: 1rem 1.4rem;
        margin: 0.4rem 0;
        display: flex; align-items: center; gap: 1rem;
        transition: all 0.2s;
    }
    .song-card:hover { border-color: #1DB954; background: #1e1e1e; transform: translateX(4px); }
    .song-rank {
        font-family: 'Montserrat', sans-serif;
        font-size: 1.4rem; font-weight: 800;
        color: #333; min-width: 2rem; text-align: center;
    }
    .song-info { flex: 1; }
    .song-name { font-weight: 600; font-size: 0.95rem; color: #fff; }
    .song-artist { font-size: 0.8rem; color: #888; margin-top: 2px; }
    .song-dist {
        font-size: 0.75rem; color: #1DB954;
        background: rgba(29,185,84,0.1);
        border-radius: 50px; padding: 0.2rem 0.7rem;
    }

    /* ── Cluster badge ── */
    .cluster-header {
        background: linear-gradient(90deg, rgba(29,185,84,0.15), transparent);
        border-left: 3px solid #1DB954;
        border-radius: 0 8px 8px 0;
        padding: 0.5rem 1rem;
        font-family: 'Montserrat', sans-serif;
        font-weight: 700; font-size: 0.9rem;
        color: #1DB954; margin: 1rem 0 0.5rem;
    }

    /* ── Buttons ── */
    .stButton > button {
        background: linear-gradient(135deg, #1DB954, #17a349) !important;
        color: #000 !important;
        border: none !important;
        border-radius: 50px !important;
        padding: 0.6rem 2rem !important;
        font-weight: 700 !important;
        font-size: 0.9rem !important;
        letter-spacing: 0.5px !important;
        transition: all 0.2s !important;
        box-shadow: 0 4px 15px rgba(29,185,84,0.3) !important;
    }
    .stButton > button:hover {
        transform: scale(1.04) !important;
        box-shadow: 0 6px 25px rgba(29,185,84,0.5) !important;
    }

    /* ── Inputs ── */
    .stTextInput > div > div > input {
        background: #1a1a1a !important;
        border: 1px solid #333 !important;
        border-radius: 50px !important;
        color: #fff !important;
        padding: 0.6rem 1.2rem !important;
        font-size: 0.9rem !important;
    }
    .stTextInput > div > div > input:focus {
        border-color: #1DB954 !important;
        box-shadow: 0 0 0 2px rgba(29,185,84,0.2) !important;
    }

    /* ── Slider ── */
    .stSlider [data-baseweb="slider"] { padding: 0.5rem 0; }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] { gap: 8px; background: transparent; border-bottom: 1px solid #282828; }
    .stTabs [data-baseweb="tab"] {
        color: #888; background: transparent;
        border-radius: 8px 8px 0 0;
        padding: 0.6rem 1.4rem;
        font-weight: 500; font-size: 0.88rem;
        border: none !important;
    }
    .stTabs [aria-selected="true"] {
        background: transparent !important;
        color: #1DB954 !important;
        border-bottom: 2px solid #1DB954 !important;
    }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        background: #111 !important;
        border-right: 1px solid #1e1e1e;
    }
    [data-testid="stSidebar"] .stRadio label {
        color: #ccc !important;
        font-size: 0.9rem;
        padding: 0.4rem 0;
    }
    [data-testid="stSidebar"] .stRadio [aria-checked="true"] + div { color: #1DB954 !important; }

    /* ── Dataframe ── */
    .stDataFrame { border-radius: 12px; overflow: hidden; border: 1px solid #282828; }

    /* ── Alerts / success ── */
    .stSuccess { background: rgba(29,185,84,0.1) !important; border: 1px solid rgba(29,185,84,0.3) !important; border-radius: 10px !important; }
    .stWarning { background: rgba(255,165,0,0.1) !important; border-radius: 10px !important; }

    /* ── Expander ── */
    .streamlit-expanderHeader { background: #181818 !important; border-radius: 10px !important; color: #ccc !important; }

    /* ── Multiselect ── */
    .stMultiSelect [data-baseweb="tag"] { background: rgba(29,185,84,0.2) !important; border-radius: 50px !important; }

    /* ── Divider ── */
    hr { border-color: #282828 !important; }

    /* ── Upload area ── */
    [data-testid="stFileUploader"] {
        background: #181818;
        border: 2px dashed #333;
        border-radius: 14px;
        padding: 1rem;
        transition: border-color 0.2s;
    }
    [data-testid="stFileUploader"]:hover { border-color: #1DB954; }

    /* ── Scrollbar ── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: #111; }
    ::-webkit-scrollbar-thumb { background: #333; border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: #1DB954; }
    </style>
""", unsafe_allow_html=True)


# ------------------ Data Loaders ------------------
@st.cache_data
def load_datasets():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    possible_dirs = [
        os.path.join(script_dir, "data"),
        os.path.join(os.getcwd(), "data"),
        os.path.join(script_dir, "..", "data"),
        "data",
    ]
    files = {"data": None, "by_genres": None, "by_year": None}
    for data_dir in possible_dirs:
        data_dir = os.path.normpath(data_dir)
        if not os.path.exists(data_dir):
            continue
        try:
            p = os.path.join(data_dir, "data.csv")
            if os.path.exists(p): files["data"] = pd.read_csv(p)
        except: pass
        try:
            p = os.path.join(data_dir, "data_by_genres.csv")
            if os.path.exists(p): files["by_genres"] = pd.read_csv(p)
        except: pass
        try:
            p = os.path.join(data_dir, "data_by_year.csv")
            if os.path.exists(p): files["by_year"] = pd.read_csv(p)
        except: pass
        if any(v is not None for v in files.values()):
            break
    return files

# ------------------ Helper Functions ------------------
def basic_overview(df, name="Dataset"):
    st.markdown(f'<div class="section-header">📊 {name}</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{df.shape[0]:,}</div><div class="stat-label">Total Rows</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="stat-card"><div class="stat-num">{df.shape[1]}</div><div class="stat-label">Columns</div></div>', unsafe_allow_html=True)
    with c3:
        missing = df.isnull().sum().sum()
        st.markdown(f'<div class="stat-card"><div class="stat-num">{missing:,}</div><div class="stat-label">Missing Values</div></div>', unsafe_allow_html=True)

    st.dataframe(df.head(10), use_container_width=True)
    with st.expander("🔍 Detailed Statistics"):
        buffer = io.StringIO()
        df.info(buf=buffer)
        st.text(buffer.getvalue())
        buffer.close()
        st.dataframe(df.describe(), use_container_width=True)

def plot_histograms(df, numeric_cols):
    st.markdown('<div class="section-header">🎚️ Feature Distributions</div>', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, col in enumerate(numeric_cols):
        with cols[i % 2]:
            fig = px.histogram(
                df, x=col, marginal="violin", nbins=40,
                title=f"{col}",
                color_discrete_sequence=["#1DB954"]
            )
            fig.update_layout(
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font_color='#aaa',
                title_font=dict(size=13, color='#fff'),
                height=280,
                margin=dict(t=40, b=20, l=20, r=20),
                showlegend=False
            )
            fig.update_xaxes(gridcolor='#222', zeroline=False)
            fig.update_yaxes(gridcolor='#222', zeroline=False)
            st.plotly_chart(fig, use_container_width=True)

def correlation_heatmap(df, numeric_cols):
    st.markdown('<div class="section-header">🧠 Feature Correlation</div>', unsafe_allow_html=True)
    corr = df[numeric_cols].corr()
    fig = go.Figure(data=go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.index,
        colorscale=[[0, '#0d2b1a'], [0.5, '#1a1a1a'], [1, '#1DB954']],
        showscale=True,
        hoverongaps=False
    ))
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='#aaa', height=550,
        margin=dict(t=20, b=20, l=20, r=20)
    )
    st.plotly_chart(fig, use_container_width=True)

def run_clustering(df, features, n_clusters=6):
    scaler = StandardScaler()
    X = scaler.fit_transform(df[features].fillna(0))
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X)
    pca = PCA(n_components=2, random_state=42)
    Xp = pca.fit_transform(X)
    df_clusters = df.copy()
    df_clusters['cluster'] = labels
    df_clusters['pc1'] = Xp[:, 0]
    df_clusters['pc2'] = Xp[:, 1]
    return df_clusters, kmeans, scaler, pca

def show_clusters(df_clusters):
    palette = ['#1DB954','#1ed760','#158a3e','#0d5c2a','#a8f5c0',
               '#56c27a','#2ecc71','#27ae60','#16a085','#1abc9c']
    fig = px.scatter(
        df_clusters, x='pc1', y='pc2',
        color=df_clusters['cluster'].astype(str),
        hover_data=['name', 'artists'],
        color_discrete_sequence=palette,
        opacity=0.8
    )
    fig.update_traces(marker=dict(size=6, line=dict(width=0)))
    fig.update_layout(
        title=dict(text='KMeans Clusters (PCA)', font=dict(color='#fff', size=16)),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(15,15,15,1)',
        font_color='#aaa', height=520,
        legend_title_text='Cluster',
        margin=dict(t=50, b=30, l=30, r=30)
    )
    fig.update_xaxes(gridcolor='#1a1a1a', zeroline=False, title='PC 1')
    fig.update_yaxes(gridcolor='#1a1a1a', zeroline=False, title='PC 2')
    st.plotly_chart(fig, use_container_width=True)

def build_recommender(df, feature_cols):
    df_feat = df[feature_cols].fillna(0).copy()
    scaler = StandardScaler()
    X = scaler.fit_transform(df_feat)
    nn = NearestNeighbors(n_neighbors=11, metric='cosine')
    nn.fit(X)
    return nn, scaler, X

def recommend_by_name(df, song_name, nn, scaler, X, feature_cols, topn=10):
    if song_name in df['name'].values:
        idx = df.index[df['name'] == song_name][0]
    else:
        choices = [str(x) for x in df['name'].dropna().unique().tolist()]
        close = get_close_matches(song_name, choices, n=5, cutoff=0.4)
        if not close:
            return None, []
        idx = df.index[df['name'] == close[0]][0]
    vec = scaler.transform(df.loc[[idx], feature_cols].fillna(0))
    distances, indices = nn.kneighbors(vec, n_neighbors=topn + 1)
    recs = [(i, float(d)) for d, i in zip(distances.flatten()[1:], indices.flatten()[1:])]
    return idx, recs


# ------------------ Sidebar ------------------
with st.sidebar:
    st.markdown("""
        <div style='text-align:center; padding: 1.5rem 0 1rem;'>
            <div style='font-size:3rem;'>🎵</div>
            <div style='font-family:Montserrat,sans-serif; font-weight:800; font-size:1.1rem; color:#1DB954; letter-spacing:-0.5px;'>Spotify Recommender</div>
            <div style='font-size:0.72rem; color:#555; margin-top:4px;'>Powered by ML</div>
        </div>
        <hr style='border-color:#1e1e1e; margin: 0.5rem 0 1.2rem;'>
    """, unsafe_allow_html=True)

    page = st.radio("Navigation", ["🏠 Home", "📈 EDA", "🎯 Clustering", "💡 Recommendation"], label_visibility="collapsed")

    st.markdown("""
        <div style='position:absolute; bottom:1.5rem; left:0; right:0; text-align:center;'>
            <div style='font-size:0.7rem; color:#333;'></div>
        </div>
    """, unsafe_allow_html=True)


# ------------------ Load Datasets ------------------
loaded = load_datasets()
data_df, by_genres_df, by_year_df = loaded.values()


# ═══════════════════════════════════════════
# HOME
# ═══════════════════════════════════════════
if page == "🏠 Home":
    st.markdown("""
        <div class="hero-bar">
            <div class="hero-title">🎧 Spotify Music Recommender</div>
            <div class="hero-sub">Explore audio features · Cluster songs · Discover what to play next</div>
        </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1], gap="large")

    with col1:
        st.markdown('<div class="section-header">📂 Auto-loaded Datasets</div>', unsafe_allow_html=True)
        for label, df in {"data.csv": data_df, "data_by_genres.csv": by_genres_df, "data_by_year.csv": by_year_df}.items():
            if df is not None:
                st.markdown(f"""
                    <div class="info-card">
                        <div style='display:flex; justify-content:space-between; align-items:center;'>
                            <span style='font-weight:600; color:#fff;'>📄 {label}</span>
                            <span style='background:rgba(29,185,84,0.15); color:#1DB954; border-radius:50px; padding:2px 12px; font-size:0.78rem; font-weight:600;'>✓ Loaded</span>
                        </div>
                        <div style='color:#555; font-size:0.8rem; margin-top:6px;'>{df.shape[0]:,} rows · {df.shape[1]} columns</div>
                    </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                    <div class="info-card" style='border-color:#333;'>
                        <div style='display:flex; justify-content:space-between; align-items:center;'>
                            <span style='font-weight:600; color:#555;'>📄 {label}</span>
                            <span style='background:rgba(255,100,0,0.1); color:#ff6400; border-radius:50px; padding:2px 12px; font-size:0.78rem;'>Not found</span>
                        </div>
                    </div>
                """, unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="section-header">📤 Upload Your Data</div>', unsafe_allow_html=True)
        up = st.file_uploader("Upload data.csv", type=['csv'], key="main")
        if up:
            data_df = pd.read_csv(up)
            st.success(f"✅ Loaded {up.name} — {data_df.shape[0]:,} rows")
        upg = st.file_uploader("Upload data_by_genres.csv (optional)", type=['csv'], key="genres")
        if upg:
            by_genres_df = pd.read_csv(upg)
            st.success(f"✅ Loaded {upg.name}")
        upy = st.file_uploader("Upload data_by_year.csv (optional)", type=['csv'], key="year")
        if upy:
            by_year_df = pd.read_csv(upy)
            st.success(f"✅ Loaded {upy.name}")

    # Feature overview
    st.markdown('<div class="section-header">✨ What You Can Do</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    for col, icon, title, desc in [
        (f1, "📊", "Explore", "Visualize distributions, correlations & genre trends across the dataset"),
        (f2, "🎯", "Cluster", "Group songs by audio DNA using KMeans + PCA dimensionality reduction"),
        (f3, "💡", "Recommend", "Enter any song and get the most similar tracks instantly"),
    ]:
        with col:
            st.markdown(f"""
                <div class="info-card" style='text-align:center; padding:2rem 1.5rem;'>
                    <div style='font-size:2.2rem; margin-bottom:0.8rem;'>{icon}</div>
                    <div style='font-family:Montserrat,sans-serif; font-weight:700; font-size:1rem; color:#fff; margin-bottom:0.5rem;'>{title}</div>
                    <div style='font-size:0.82rem; color:#666; line-height:1.5;'>{desc}</div>
                </div>
            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════
# EDA
# ═══════════════════════════════════════════
elif page == "📈 EDA":
    st.markdown("""
        <div class="hero-bar" style='padding:1.8rem 2.5rem;'>
            <div class="hero-title" style='font-size:2rem;'>📊 Exploratory Data Analysis</div>
            <div class="hero-sub">Uncover patterns in Spotify's audio feature space</div>
        </div>
    """, unsafe_allow_html=True)

    if data_df is None:
        st.warning("⚠️ Please upload or load the main dataset from the Home page.")
    else:
        sampled_df = get_sample(data_df)
        tabs = st.tabs(["🧾 Overview", "📉 Distributions", "🔥 Correlation", "🎼 Genres & Years"])

        with tabs[0]:
            basic_overview(sampled_df, "Main Songs Dataset")

        with tabs[1]:
            numeric_cols = [c for c in sampled_df.columns if pd.api.types.is_numeric_dtype(sampled_df[c])]
            if numeric_cols:
                plot_histograms(sampled_df, numeric_cols)
            else:
                st.info("No numeric columns found.")

        with tabs[2]:
            numeric_cols = [c for c in sampled_df.columns if pd.api.types.is_numeric_dtype(sampled_df[c])]
            if len(numeric_cols) >= 2:
                correlation_heatmap(sampled_df, numeric_cols)

        with tabs[3]:
            g1, g2 = st.columns(2)
            with g1:
                if by_genres_df is not None:
                    st.markdown('<div class="section-header">🎼 By Genre</div>', unsafe_allow_html=True)
                    st.dataframe(by_genres_df.head(20), use_container_width=True)
            with g2:
                if by_year_df is not None:
                    st.markdown('<div class="section-header">📅 By Year</div>', unsafe_allow_html=True)
                    st.dataframe(by_year_df.head(20), use_container_width=True)


# ═══════════════════════════════════════════
# CLUSTERING
# ═══════════════════════════════════════════
elif page == "🎯 Clustering":
    st.markdown("""
        <div class="hero-bar" style='padding:1.8rem 2.5rem;'>
            <div class="hero-title" style='font-size:2rem;'>🎯 KMeans Clustering</div>
            <div class="hero-sub">Group songs by their audio fingerprint using unsupervised learning</div>
        </div>
    """, unsafe_allow_html=True)

    if data_df is None:
        st.warning("⚠️ Please upload data first.")
    else:
        default_features = ['danceability','energy','loudness','speechiness',
                            'acousticness','instrumentalness','liveness','valence','tempo']

        c1, c2 = st.columns([3, 1], gap="large")
        with c1:
            feat_selection = st.multiselect(
                "🎚️ Select audio features",
                options=data_df.columns.tolist(),
                default=[c for c in default_features if c in data_df.columns]
            )
        with c2:
            n_clusters = st.slider("Number of clusters (K)", 2, 20, 6)

        st.markdown('<div class="feature-pills">' +
            ''.join([f'<span class="pill">{f}</span>' for f in feat_selection]) +
            '</div>', unsafe_allow_html=True)

        if st.button("🚀 Run Clustering"):
            if len(feat_selection) < 2:
                st.error("Please select at least 2 features.")
            else:
                with st.spinner("Training KMeans..."):
                    df_clusters, _, _, _ = cached_kmeans(get_sample(data_df), feat_selection, n_clusters)
                st.success(f"✅ Found {n_clusters} clusters across {len(df_clusters):,} songs!")
                show_clusters(df_clusters)

                st.markdown('<div class="section-header">🎵 Sample Songs per Cluster</div>', unsafe_allow_html=True)
                cols = st.columns(min(3, n_clusters))
                for i, cl in enumerate(sorted(df_clusters['cluster'].unique())):
                    with cols[i % 3]:
                        st.markdown(f'<div class="cluster-header">Cluster {cl}</div>', unsafe_allow_html=True)
                        sample = df_clusters[df_clusters['cluster'] == cl][['name','artists']].sample(
                            min(5, len(df_clusters[df_clusters['cluster'] == cl]))
                        )
                        for _, row in sample.iterrows():
                            st.markdown(f"""
                                <div class="song-card">
                                    <div class="song-info">
                                        <div class="song-name">{str(row['name'])[:30]}</div>
                                        <div class="song-artist">{str(row['artists'])[:28]}</div>
                                    </div>
                                </div>
                            """, unsafe_allow_html=True)


# ═══════════════════════════════════════════
# RECOMMENDATION
# ═══════════════════════════════════════════
elif page == "💡 Recommendation":
    st.markdown("""
        <div class="hero-bar" style='padding:1.8rem 2.5rem;'>
            <div class="hero-title" style='font-size:2rem;'>💡 Song Recommender</div>
            <div class="hero-sub">Nearest-neighbor cosine similarity across audio features</div>
        </div>
    """, unsafe_allow_html=True)

    if data_df is None:
        st.warning("⚠️ Please upload your main dataset first.")
    else:
        candidate_features = ['danceability','energy','loudness','speechiness',
                              'acousticness','instrumentalness','liveness','valence','tempo']
        feature_cols = [c for c in candidate_features if c in data_df.columns]
        if not feature_cols:
            feature_cols = [c for c in data_df.columns if pd.api.types.is_numeric_dtype(data_df[c])][:10]

        st.markdown('<div class="feature-pills">' +
            ''.join([f'<span class="pill">{f}</span>' for f in feature_cols]) +
            '</div>', unsafe_allow_html=True)

        c1, c2, c3 = st.columns([3, 1, 1], gap="medium")
        with c1:
            song_input = st.text_input("🎵 Enter a song title", placeholder="e.g. Blinding Lights, Shape of You...")
        with c2:
            top_n = st.slider("Results", 1, 20, 10)
        with c3:
            st.markdown("<br>", unsafe_allow_html=True)
            search_btn = st.button("🔍 Find Similar Songs")

        if search_btn:
            with st.spinner("Building model & searching..."):
                nn_model, scaler_model, X_matrix = cached_recommender(get_sample(data_df), feature_cols)

            if not song_input.strip():
                st.error("Please enter a song title.")
            else:
                idx, recs = recommend_by_name(
                    data_df, song_input.strip(),
                    nn_model, scaler_model, X_matrix,
                    feature_cols, topn=top_n
                )

                if idx is None:
                    st.warning("No match found — try a different name.")
                    close_matches = get_close_matches(song_input, [str(x) for x in data_df['name'].dropna().unique().tolist()], n=5, cutoff=0.3)
                    if close_matches:
                        st.markdown("**Did you mean:**")
                        st.markdown('<div class="feature-pills">' +
                            ''.join([f'<span class="pill">{m}</span>' for m in close_matches]) +
                            '</div>', unsafe_allow_html=True)
                else:
                    # Query song
                    query = data_df.loc[idx]
                    st.markdown(f"""
                        <div class="section-header">🎧 Playing</div>
                        <div class="info-card" style='border-color:#1DB954; background: linear-gradient(135deg,rgba(29,185,84,0.08),#181818);'>
                            <div style='font-family:Montserrat,sans-serif; font-size:1.3rem; font-weight:800; color:#fff;'>🎵 {query.get("name","")}</div>
                            <div style='color:#888; font-size:0.85rem; margin-top:4px;'>by {query.get("artists","")}</div>
                        </div>
                    """, unsafe_allow_html=True)

                    # Recommendations
                    st.markdown('<div class="section-header">🎶 You might also like</div>', unsafe_allow_html=True)
                    for rank, (i, dist) in enumerate(recs, 1):
                        row = data_df.loc[i]
                        similarity = round((1 - dist) * 100, 1)
                        st.markdown(f"""
                            <div class="song-card">
                                <div class="song-rank">#{rank}</div>
                                <div class="song-info">
                                    <div class="song-name">{str(row.get("name",""))}</div>
                                    <div class="song-artist">{str(row.get("artists",""))}</div>
                                </div>
                                <div class="song-dist">{similarity}% match</div>
                            </div>
                        """, unsafe_allow_html=True)