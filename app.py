import streamlit as st
from music_engine import load_data, prepare_data, recommend

st.title("🎵 Music Recommendation System")

df = load_data()
df, scaled_features = prepare_data(df)

song = st.selectbox(
    "Select a song",
    df['track_name'].unique()
)

if st.button("Recommend"):
    recommendations = recommend(song, df, scaled_features)

    if recommendations:
        st.subheader("Recommended Songs:")
        for s in recommendations:
            st.write("🎶", s)
    else:
        st.write("Song not found!")
