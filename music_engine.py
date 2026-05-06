import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity


def load_data():
    df = pd.read_csv("data/songs.csv")
    return df


def prepare_data(df):
    features = ['danceability', 'energy', 'loudness', 'tempo']
    df = df.dropna(subset=features)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(df[features])

    return df, scaled_features


def recommend(song_name, df, scaled_features):
    if song_name not in df['track_name'].values:
        return []

    index = df[df['track_name'] == song_name].index[0]

    # Compute similarity only for selected song
    similarity_scores = cosine_similarity(
        [scaled_features[index]],
        scaled_features
    )[0]

    scores = list(enumerate(similarity_scores))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)

    recommended = []
    for i in scores[1:6]:
        recommended.append(df.iloc[i[0]]['track_name'])

    return recommended
