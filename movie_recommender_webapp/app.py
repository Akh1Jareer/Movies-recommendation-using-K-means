from flask import Flask, render_template, request
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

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

# Select and scale features
X = df[["Average_Rating", "Rating_Count"]]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# K-Means model
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(X_scaled)


def recommend_movies(movie_title, number_of_recommendations=5):
    movie = df[df["title"].str.contains(movie_title, case=False, na=False)]

    if movie.empty:
        return None, []

    selected = movie.iloc[0]

    recommendations = df[
        (df["Cluster"] == selected["Cluster"]) &
        (df["title"] != selected["title"])
    ].sort_values(
        by="Average_Rating",
        ascending=False
    ).head(number_of_recommendations)

    results = recommendations[
        ["title", "genres", "Average_Rating", "Rating_Count"]
    ].to_dict("records")

    return selected.to_dict(), results


@app.route("/", methods=["GET", "POST"])
def home():
    selected_movie = None
    recommendations = []
    query = ""

    if request.method == "POST":
        query = request.form.get("movie", "").strip()
        selected_movie, recommendations = recommend_movies(query, 5)

    # A few popular/example titles for quick testing
    examples = ["Toy Story", "Jumanji", "The Godfather", "Fight Club"]

    return render_template(
        "index.html",
        selected_movie=selected_movie,
        recommendations=recommendations,
        query=query,
        examples=examples,
        movie_count=len(df)
    )


if __name__ == "__main__":
    app.run(debug=True)
