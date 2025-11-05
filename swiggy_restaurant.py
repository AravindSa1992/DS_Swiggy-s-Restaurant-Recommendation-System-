import streamlit as st
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------------------------------------
# 🗂️ File Paths
# -----------------------------------------------------------
ENCODED_PATH = r"C:\Users\megal\Desktop\PROJECT4\encoded_data.csv"
CLEANED_PATH = r"C:\Users\megal\Desktop\PROJECT4\cleaned_data.csv"

# -----------------------------------------------------------
# 🚀 Load Data
# -----------------------------------------------------------
@st.cache_data
def load_data():
    """Load encoded and cleaned restaurant datasets."""
    df_encoded = pd.read_csv(ENCODED_PATH)
    df_cleaned = pd.read_csv(CLEANED_PATH)
    return df_encoded, df_cleaned

df_encoded, df_cleaned = load_data()

st.title("🍽️ Restaurant Recommendation System")
st.caption("Find similar restaurants using **K-Means Clustering** + **Cosine Similarity**.")

# -----------------------------------------------------------
# ⚙️ Clustering
# -----------------------------------------------------------
@st.cache_data
def cluster_data(df, n_clusters=8):
    """Perform K-Means clustering on numeric features."""
    df_num = df.select_dtypes(include='number')
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df_num)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(scaled)

    df_clustered = df_num.copy()
    df_clustered["Cluster"] = clusters
    return df_clustered

df_clustered = cluster_data(df_encoded)
df_cleaned["Cluster"] = df_clustered["Cluster"]

# -----------------------------------------------------------
# 🎯 Recommendation Function (Memory-Safe)
# -----------------------------------------------------------
def recommend(restaurant_name, top_n=5):
    """Recommend similar restaurants within the same cluster."""
    if restaurant_name not in df_cleaned["name"].values:
        st.warning("⚠️ Restaurant not found in dataset.")
        return pd.DataFrame()

    # 1️⃣ Get cluster of selected restaurant
    cluster = df_cleaned.loc[df_cleaned["name"] == restaurant_name, "Cluster"].iloc[0]

    # 2️⃣ Filter to that cluster
    cluster_encoded = df_clustered[df_clustered["Cluster"] == cluster].drop(columns="Cluster")
    cluster_cleaned = df_cleaned[df_cleaned["Cluster"] == cluster].reset_index(drop=True)

    # If only one restaurant in this cluster
    if len(cluster_cleaned) < 2:
        return pd.DataFrame()

    # 3️⃣ Get feature vector for selected restaurant
    idx = cluster_cleaned[cluster_cleaned["name"] == restaurant_name].index[0]
    target_vector = cluster_encoded.iloc[idx].values.reshape(1, -1)

    # 4️⃣ ✅ Compute cosine similarity ONLY with this vector (memory efficient)
    scores = cosine_similarity(target_vector, cluster_encoded)[0]

    # 5️⃣ Rank by similarity and exclude itself
    top_indices = scores.argsort()[::-1][1:top_n+1]

    # 6️⃣ Return recommendations
    return cluster_cleaned.loc[top_indices, ["name", "city", "cuisine"]]

# -----------------------------------------------------------
# 🎛️ Streamlit UI
# -----------------------------------------------------------
st.subheader("🔍 Find Similar Restaurants")

restaurant = st.selectbox("Choose a restaurant:", sorted(df_cleaned["name"].dropna().unique()))
top_n = st.slider("Number of recommendations:", 1, 10, 5)

if st.button("Get Recommendations"):
    recs = recommend(restaurant, top_n)
    if recs.empty:
        st.info("No similar restaurants found in this cluster.")
    else:
        st.success(f"Top {top_n} restaurants similar to **{restaurant}**:")
        st.dataframe(recs)

# -----------------------------------------------------------
# 💾 Save Data Option
# -----------------------------------------------------------
if st.checkbox("Save clustered datasets"):
    encoded_out = r"C:\Users\megal\Desktop\PROJECT4\encoded_data_clustered.csv"
    cleaned_out = r"C:\Users\megal\Desktop\PROJECT4\cleaned_data_with_clusters.csv"
    df_clustered.to_csv(encoded_out, index=False)
    df_cleaned.to_csv(cleaned_out, index=False)
    st.success("✅ Clustered datasets saved successfully!")
    st.write(f"📁 Encoded data saved at: {encoded_out}")
    st.write(f"📁 Cleaned data saved at: {cleaned_out}")

# -----------------------------------------------------------
# 📊 Cluster Overview
# -----------------------------------------------------------
if st.checkbox("Show cluster summary"):
    summary = df_cleaned["Cluster"].value_counts().reset_index()
    summary.columns = ["Cluster", "Count"]
    st.write(summary)
    st.bar_chart(summary.set_index("Cluster"))
