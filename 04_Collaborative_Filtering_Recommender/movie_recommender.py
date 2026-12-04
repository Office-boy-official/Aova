"""
Aim: Developing a recommendation system using collaborative filtering or deep learning approaches.
"""

from pathlib import Path
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler


def build_similarity_matrix(ratings_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(ratings_path)
    interaction_matrix = df.pivot(index="userId", columns="movieId", values="rating").fillna(0)
    scaler = StandardScaler(with_mean=False)
    interaction_matrix_scaled = scaler.fit_transform(interaction_matrix)
    user_similarity = cosine_similarity(interaction_matrix_scaled)
    user_similarity_df = pd.DataFrame(
        user_similarity,
        index=interaction_matrix.index,
        columns=interaction_matrix.index,
    )
    return interaction_matrix, user_similarity_df


def recommend(
    user_id: int,
    interaction_matrix: pd.DataFrame,
    user_similarity_df: pd.DataFrame,
    k: int = 5,
) -> list[int]:
    similar_users = user_similarity_df[user_id].sort_values(ascending=False)[1 : k + 1]
    similar_users_ratings = interaction_matrix.loc[similar_users.index]
    weighted_ratings = similar_users_ratings.T.dot(similar_users)
    user_rated = interaction_matrix.loc[user_id]
    recommendations = weighted_ratings[user_rated == 0].sort_values(ascending=False).head(k)
    return [int(movie_id) for movie_id in recommendations.index.tolist()]


def main() -> None:
    ratings_path = Path(__file__).resolve().parent / "ratings.csv"
    interaction_matrix, user_similarity_df = build_similarity_matrix(ratings_path)

    available_users = list(interaction_matrix.index)
    print(f"Available User IDs: {available_users}")

    try:
        raw_input = input("Enter User ID (default 2): ").strip()
    except EOFError:
        raw_input = ""

    user_id = int(raw_input) if raw_input else 2

    if user_id not in user_similarity_df.index:
        print(f"User ID {user_id} not found. Available users: {available_users}")
        return

    recommendations = recommend(user_id, interaction_matrix, user_similarity_df, k=5)
    print(f"Recommendations for User {user_id}: {recommendations}")


if __name__ == "__main__":
    main()
