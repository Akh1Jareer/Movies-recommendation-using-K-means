import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Load datasets
movies = pd.read_csv("movies.csv")
ratings = pd.read_csv("ratings.csv")

# Calculate average rating and number of ratings for each movie
movie_stats = ratings.groupby("movieId").agg(
    Average_Rating=("rating", "mean"),
    Rating_Count=("rating", "count")
).reset_index()

# Merge movie information with ratings
df = movies.merge(movie_stats, on="movieId")

# Select features for clustering
X = df[["Average_Rating", "Rating_Count"]]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Create K-Means model
kmeans = KMeans(
    n_clusters=5,
    random_state=42,
    n_init=10
)

# Assign each movie to a cluster
df["Cluster"] = kmeans.fit_predict(X_scaled)

# Function to recommend movies
def recommend_movies(movie_title, number_of_recommendations=5):

    # Find selected movie
    movie = df[df["title"].str.contains(
        movie_title,
        case=False,
        na=False
    )]

    if movie.empty:
        print("Movie not found.")
        return

    selected_cluster = movie.iloc[0]["Cluster"]

    # Find movies from the same cluster
    recommendations = df[
        (df["Cluster"] == selected_cluster) &
        (df["title"] != movie.iloc[0]["title"])
    ].sort_values(
        by="Average_Rating",
        ascending=False
    ).head(number_of_recommendations)

    print(f"\nMovies similar to: {movie.iloc[0]['title']}")
    print("--------------------------------")

    for title in recommendations["title"]:
        print("🎬", title)


# Example
recommend_movies("Toy Story")