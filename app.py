import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

print("⏳ Loading universal recommendation engine...")

# Dataset loading and initial filtering
try:
    df = pd.read_csv('TMDB 10000 Movies Dataset.csv')
    new_df = df[['id', 'title', 'overview', 'vote_average']].copy()
except FileNotFoundError:
    print("❌ Error: 'dataset.csv' not found. Please check the file path.")
    exit()

# Handling missing values in movie plots
new_df['overview'] = new_df['overview'].fillna('')

# Standardizing text data for vectorization
new_df['tags'] = new_df['overview'].apply(lambda x: str(x).lower())

# Vectorizing movie plots (Top 5000 frequent terms, removing standard English stop words)
cv = CountVectorizer(max_features=5000, stop_words='english')
vectors = cv.fit_transform(new_df['tags']).toarray()

# Computing angular similarity matrix
similarity = cosine_similarity(vectors)

print("✅ System Ready! Hollywood & Bollywood search online 🚀")

def recommend(movie_name):
    movie_name_lower = movie_name.strip().lower()
    titles_lower = new_df['title'].str.lower().values
    
    if movie_name_lower not in titles_lower:
        print(f"\n❌ Error: '{movie_name}' not found in the dataset. Please verify the spelling.")
        return
        
    # Extracting index for the matched movie
    movie_index = np.where(titles_lower == movie_name_lower)[0][0]
    
    # Sorting similarity scores and extracting top 5 matches (excluding the movie itself)
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
    
    print(f"\n🎯 Recommendations for '{movie_name}':")
    print("-" * 65)
    
    for i in movies_list:
        title = new_df.iloc[i[0]].title
        raw_rating = new_df.iloc[i[0]].vote_average
        
        # Scaling rating out of 5 stars
        rating_out_of_5 = round(raw_rating / 2, 1)
        print(f"🎬 {title:<45} ⭐ Rating: {rating_out_of_5}/5")
        
    print("-" * 65)

# Main interactive runtime loop
if __name__ == "__main__":
    while True:
        user_input = input("\nEnter movie name (or type 'exit' to quit): ").strip()
        if user_input.lower() == 'exit':
            print("Goodbye! Happy binging! 🍿")
            break
        if not user_input:
            continue
        recommend(user_input)