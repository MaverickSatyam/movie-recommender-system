import os
import dotenv
import json
import pandas as pd
import numpy as np
import pickle
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import firebase_admin
from firebase_admin import credentials, firestore

# ----------------------------
# 1. Load Firebase Credentials
# ----------------------------
firebase_creds = dotenv.get_key(".env", "FIREBASE_CREDENTIALS")
if not firebase_creds:
    raise ValueError("FIREBASE_CREDENTIALS environment variable not set")

try:
    cred_dict = json.loads(firebase_creds)
    cred = credentials.Certificate(cred_dict)
    firebase_admin.initialize_app(cred)
    db = firestore.client()
except Exception as e:
    raise RuntimeError(f"Failed to initialize Firebase: {e}")

# ----------------------------
# 2. Load ENRICHED Data on Startup
# ----------------------------
try:
    # UPDATED: Loading the new enriched files
    df_movies = pd.read_csv("movies_enriched.csv")
    
    with open("embeddings_enriched.pkl", "rb") as f:
        embeddings = pickle.load(f)
        
    print(f"Data loaded: {len(df_movies)} items.")
except FileNotFoundError as e:
    raise RuntimeError(f"Required data files not found: {e}. Did you run the upgraded pipeline?")

# ----------------------------
# 3. FastAPI App Setup
# ----------------------------
app = FastAPI(title="Semantic Movie & TV Recommender")
# 1. Define the origins that are allowed to access your API
origins = [
    "http://localhost:4000",          # Local Vue Development Server
    "http://127.0.0.1:4000",          # In case of IP difference
    "http://localhost:5173",          # Common Vue/Vite default port
    "https://the-watchlyst.web.app",  # deployed Firebase Hosting URL
    "https://the-watchlyst.firebaseapp.com",
    # When deployed to Render, you will need to add your front-end's domain here, e.g.:
    # "https://your-frontend-app.onrender.com", 
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,              # List of allowed origins
    allow_credentials=True,             # Allow cookies/authorization headers
    allow_methods=["*"],                # Allow all methods (GET, POST, etc.)
    allow_headers=["*"],                # Allow all request headers
)
class RecommendRequest(BaseModel):
    user_id: str
    top_n: int = 15
    diversity_lambda: float = 0.0  # 0.0 = Pure Relevance, 1.0 = Pure Diversity

# ----------------------------
# 4. Recommendation Logic (MMR)
# ----------------------------
def generate_recommendations(user_watchlist_ids, df, emb, top_n=10, diversity_lambda=0):
    """
    Generates recommendations using Maximal Marginal Relevance (MMR).
    """
    # Ensure IDs are strings for comparison
    df['id'] = df['id'].astype(str)
    
    # 1. Find indices of movies the user has watched
    watch_indices = [
        df.index[df['id'] == str(mid)][0]
        for mid in user_watchlist_ids
        if str(mid) in df['id'].values
    ]
    
    if not watch_indices:
        return []

    # 2. Create User Profile Vector (Average of watched movie embeddings)
    user_profile = emb[watch_indices].mean(axis=0)
    
    # 3. Calculate Similarity of ALL movies to this User Profile
    # This creates a "Relevance Score" for every movie
    sim_scores = (emb @ user_profile.T)

    # 4. Exclude watched movies
    sim_scores[watch_indices] = -np.inf

    # 5. OPTIMIZATION: Filter to top 100 most relevant candidates
    # We only apply expensive MMR re-ranking to the top candidates
    candidate_indices = np.argsort(sim_scores)[::-1][:100] 
    
    # 6. MMR Selection Loop
    recommended_indices = []
    
    while len(recommended_indices) < top_n and len(candidate_indices) > 0:
        if not recommended_indices:
            # First item is just the most relevant
            best_idx = candidate_indices[0]
            recommended_indices.append(best_idx)
            # Remove from candidates
            candidate_indices = candidate_indices[candidate_indices != best_idx]
        else:
            # MMR Calculation
            # We want high relevance (sim_scores) AND high diversity (low sim to already picked)
            
            # Get embeddings of items we already chose
            selected_embs = emb[recommended_indices]
            
            best_mmr = -np.inf
            best_idx = -1
            
            for idx in candidate_indices:
                relevance = sim_scores[idx]
                
                # Calculate "redundancy": max similarity to any already picked item
                current_emb = emb[idx]
                diversity_penalty = np.max(selected_embs @ current_emb.T) 
                
                # MMR Formula: Relevance - (Lambda * Redundancy)
                # Note: Adjust formula based on your slider preference.
                # Here: High lambda = High penalty on redundancy (More diverse)
                mmr_score = (1 - diversity_lambda) * relevance - (diversity_lambda * diversity_penalty)
                
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = idx
            
            recommended_indices.append(best_idx)
            candidate_indices = candidate_indices[candidate_indices != best_idx]

    # 7. Return enriched results
    # Select columns to return to the frontend
    return df.iloc[recommended_indices][[
        'id', 'title', 'poster_path', 
        'release_date', 'vote_average', 'genre_names'
    ]].fillna("").to_dict('records')

# ----------------------------
# 5. API Endpoint
# ----------------------------
@app.post("/recommend")
def recommend(request: RecommendRequest):
    try:
        user_id = request.user_id
        top_n = request.top_n
        diversity_lambda = request.diversity_lambda

        # A. Fetch Watchlist
        watchlist_ref = db.collection("users").document(user_id).collection("watchlist")
        docs = list(watchlist_ref.stream())
        
        if not docs:
            return {"status": "skipped", "message": "No watch history found.", "recommendations": []}

        user_watchlist_ids = []
        for doc in docs:
            data = doc.to_dict()
            # Handle potential field name differences (movieId vs id)
            mid = data.get("movieId") or data.get("id")
            if mid:
                user_watchlist_ids.append(str(mid))

        # B. Generate Recommendations
        recommendations = generate_recommendations(
            user_watchlist_ids, df_movies, embeddings, top_n, diversity_lambda
        )
        
        if not recommendations:
             return {"status": "empty", "message": "Could not generate recommendations.", "recommendations": []}

        # C. Save to Firestore
        doc_id = "latest_recommendations"
        data_to_save = {
            "movies": recommendations,
            "generated_at": firestore.SERVER_TIMESTAMP,
            "watchlistLastChanged": firestore.SERVER_TIMESTAMP
        }
        
        db.collection("users").document(user_id)\
          .collection("recommended_movies").document(doc_id)\
          .set(data_to_save)

        return {
            "status": "success",
            "recommended_count": len(recommendations),
            #"recommendations": recommendations
        }

    except Exception as e:
        print(f"Error: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Health check
@app.get("/")
def health_check():
    return {"status": "running", "movies_loaded": len(df_movies)}