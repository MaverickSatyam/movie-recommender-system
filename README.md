# Semantic Movie Recommender API

A FastAPI-based recommendation engine that uses Sentence Transformers to provide semantic movie suggestions based on a user's Firestore watchlist.

## 🚀 Deployment on Render

This project is configured for deployment via **Docker**.

### Environment Variables
To run this app, you must set the following in Render:
- `FIREBASE_CREDENTIALS`: The full JSON string of your Firebase Service Account key.

### Local Setup
1. Install dependencies: `pip install -r requirements.txt`
2. Run the pipeline to generate data: `python movie_pipeline_upgraded.py`
3. Start the API: `uvicorn app:app --reload`

## 🛠 Tech Stack
- **FastAPI**: API Framework
- **Firebase/Firestore**: Database & Auth
- **Sentence-Transformers**: NLP for semantic similarity
- **Pandas/Numpy**: Data processing