import joblib, numpy as np, pandas as pd, streamlit as st
from movie_ml import NUM

@st.cache_resource
def load(): return joblib.load("model.joblib")
try:
    a = load()
except FileNotFoundError:
    st.error("model.joblib not found. Run the notebook or train.py first."); st.stop()
pipe, movies = a["pipeline"], a["movies"]
feat = pipe[0]
st.title("🎬 Movie Grouping")
mode = st.radio("Input", ["Existing movie", "New movie"], horizontal=True)
picked = None
if mode == "Existing movie":
    q = st.text_input("Search title", "Toy Story")
    hits = movies[movies.title.str.contains(q, case=False, regex=False)].head(50)
    if hits.empty: st.info("No matching title."); st.stop()
    picked = st.selectbox("Movie", hits.index, format_func=lambda i: f"{hits.title[i]} ({hits.year[i]:.0f})")
    row = movies.loc[[picked]].rename(columns={"overview": "text"})
    z = a["Z"][picked:picked+1]; k = int(movies.cluster[picked])
    st.write(row.text.iloc[0]); st.caption(", ".join(row.genre_list.iloc[0]))
else:
    genres = st.multiselect("Genres", list(feat.mlb_.classes_))
    text = st.text_area("Plot summary (English)")
    lang = st.selectbox("Language", feat.top_lang_ + ["other"])
    st.caption("Numbers are optional; empty values use the training median.")
    vals = {c: st.number_input(c, value=None, min_value=0.0) for c in NUM}
    if not st.button("Predict cluster"): st.stop()
    if not genres or len(text.strip()) <= 20:
        st.warning("Choose a genre and write a plot longer than 20 characters."); st.stop()
    if vals["budget"] is not None and vals["budget"] < 1000: vals["budget"] = None
    if vals["runtime"] == 0: vals["runtime"] = None
    row = pd.DataFrame([dict(genre_list=genres, text=text, original_language=lang, **vals)])
    z = pipe[0].transform(row); k = int(pipe[1].predict(z)[0])
c = a["info"][k]
st.success(f"Cluster {k}: {c['label']}")
st.write(f"**Size:** {c['size']:,}  \n**Genres:** {c['genres']}  \n**Keywords:** {', '.join(c['keywords'])}")
pool = movies[(movies.cluster == k) & (movies.index != picked)]
d = np.linalg.norm(a["Z"][pool.index] - z, axis=1); order = d.argsort()[:10]
out = pool.iloc[order][["title", "year", "original_language"]].assign(distance=d[order].round(3))
st.subheader("Most similar movies"); st.dataframe(out, hide_index=True)
