import pandas as pd
import numpy as np
import dotenv
import pickle
from tmdbv3api import TMDb, Movie, TV, Genre
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm  # You may need to pip install tqdm

# ----------------------------
# 1. TMDB API Setup
# ----------------------------
tmdb = TMDb()
tmdb.api_key = dotenv.get_key(".env", "TMDB_API_KEY")
print(tmdb.api_key)
if not tmdb.api_key:
    raise ValueError("TMDB_API_KEY environment variable not set")
tmdb.language = 'en'
# Reduce connection errors by setting a wait time if needed
tmdb.wait_on_rate_limit = True 

movie_api = Movie()
tv_api = TV()
genre_api = Genre()

# Fetch Genre Maps
print("Fetching Genre maps...")
try:
    movie_genres = genre_api.movie_list()
    movie_genre_map = {g['id']: g['name'] for g in movie_genres}
    tv_genres = genre_api.tv_list()
    tv_genre_map = {g['id']: g['name'] for g in tv_genres}
    genre_map = {**movie_genre_map, **tv_genre_map}
except Exception as e:
    print(f"Error fetching genres: {e}")
    genre_map = {}

# ----------------------------
# 2. Configuration
# ----------------------------
NUM_PAGES = 100
POPULARITY_THRESHOLD = 10
YEAR_THRESHOLD = 1980
VOTE_THRESHOLD = 6.0

# ----------------------------
# 3. Helper Functions
# ----------------------------

def get_credits_and_keywords(item_id, item_type):
    """
    Fetches detailed info including Cast, Director, and Keywords.
    """
    try:
        if item_type == 'movie':
            # append_to_response gets extra data in one HTTP call
            details = movie_api.details(item_id, append_to_response="credits,keywords")
            
            # Extract Keywords
            keywords = [k['name'] for k in details.keywords.get('keywords', [])][:8]
            
            # Extract Cast (Top 5)
            cast = [c['name'] for c in details.credits.get('cast', [])][:5]
            
            # Extract Director
            crew = details.credits.get('crew', [])
            director = next((c['name'] for c in crew if c['job'] == 'Director'), "Unknown")
            
            return keywords, cast, director

        elif item_type == 'tv':
            details = tv_api.details(item_id, append_to_response="credits,keywords")
            
            # TV keywords are sometimes under 'results' inside keywords
            kw_data = details.keywords.get('results', []) if 'results' in details.keywords else details.keywords.get('keywords', [])
            keywords = [k['name'] for k in kw_data][:8]
            
            cast = [c['name'] for c in details.credits.get('cast', [])][:5]
            
            # TV usually has 'Created By' instead of Director
            created_by = [c['name'] for c in details.created_by]
            director = created_by[0] if created_by else "Unknown"
            
            return keywords, cast, director

    except Exception as e:
        # print(f"Error fetching details for {item_id}: {e}")
        return [], [], "Unknown"

def process_item_basic(m, item_type):
    """Basic filter check before we waste an API call on details."""
    try:
        date_attr = 'release_date' if item_type == 'movie' else 'first_air_date'
        date_val = getattr(m, date_attr, None)
        
        # Basic Validation
        if (m.popularity < POPULARITY_THRESHOLD or 
            m.vote_average < VOTE_THRESHOLD or 
            not date_val or 
            int(str(date_val)[:4]) < YEAR_THRESHOLD):
            return None

        # Base Object
        return {
            "id": m.id,
            "type": item_type,
            "title": m.name if item_type == "tv" else m.title,
            "genre_ids": m.genre_ids,
            "release_date": date_val,
            "overview": m.overview or "",
            "poster_path": m.poster_path,
            "popularity": m.popularity,
            "vote_average": m.vote_average
        }
    except:
        return None

# ----------------------------
# 4. The Fetch Loop
# ----------------------------
items = []

print(f"Fetching {NUM_PAGES} pages of Movies and TV...")

# --- Process Movies ---
for page in tqdm(range(1, NUM_PAGES+1), desc="Movies"):
    try:
        results = movie_api.popular(page=page)
        for m in results:
            item = process_item_basic(m, "movie")
            if item:
                # If it passes basic filters, fetch details
                kws, cast, director = get_credits_and_keywords(item['id'], "movie")
                item['keywords'] = kws
                item['cast'] = cast
                item['director'] = director
                item['genre_names'] = [genre_map.get(gid, "") for gid in item['genre_ids']]
                items.append(item)
    except Exception as e:
        print(f"Error on Movie Page {page}: {e}")

# --- Process TV ---
for page in tqdm(range(1, NUM_PAGES+1), desc="TV Shows"):
    try:
        results = tv_api.popular(page=page)
        for m in results:
            item = process_item_basic(m, "tv")
            if item:
                kws, cast, director = get_credits_and_keywords(item['id'], "tv")
                item['keywords'] = kws
                item['cast'] = cast
                item['director'] = director
                item['genre_names'] = [genre_map.get(gid, "") for gid in item['genre_ids']]
                items.append(item)
    except Exception as e:
        print(f"Error on TV Page {page}: {e}")

print(f"Total Fetched: {len(items)}")

# ----------------------------
# 5. Save Data
# ----------------------------
df = pd.DataFrame(items)
df = df.drop_duplicates(subset=['id']).reset_index(drop=True)
df.to_csv("movies_enriched.csv", index=False)
print("Saved movies_enriched.csv")

# ----------------------------
# 6. Compute Embeddings (The "Soup")
# ----------------------------
print("Computing Embeddings...")
model = SentenceTransformer('all-mpnet-base-v2')

def create_soup(row):
    # We label the data so the model understands the semantic relationship
    # Keywords are high priority, so we put them early
    
    genres = " ".join(row['genre_names'])
    keywords = " ".join(row['keywords'])
    cast = " ".join(row['cast'])
    director = row['director']
    
    # The text structure:
    # "Keywords: space future. Genres: Sci-Fi. Director: Nolan. Cast: Matthew McConaughey. Plot: A team of explorers..."
    soup = (
        f"Keywords: {keywords} "
        f"Genres: {genres} "
        f"Director: {director} "
        f"Cast: {cast} "
        f"Title: {row['title']} "
        f"Plot: {row['overview']}"
    )
    return soup

feature_texts = df.apply(create_soup, axis=1).tolist()

# Generate and Save
embeddings = model.encode(feature_texts, convert_to_numpy=True, show_progress_bar=True)

with open("embeddings_enriched.pkl", "wb") as f:
    pickle.dump(embeddings, f)

# Compute Similarity
similarity_matrix = cosine_similarity(embeddings)
np.save("similarity_enriched.npy", similarity_matrix)

print("Pipeline Complete! Created 'movies_enriched.csv', 'embeddings_enriched.pkl', and 'similarity_enriched.npy'")