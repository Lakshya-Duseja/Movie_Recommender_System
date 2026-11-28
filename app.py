import os
from flask import Flask, render_template, request
import pandas as pd
from surprise import dump

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load trained SVD model
model_path = os.path.join(BASE_DIR, "svd_model")
if not os.path.exists(model_path) and os.path.exists(os.path.join(BASE_DIR, "svd_model.pkl")):
    model_path = os.path.join(BASE_DIR, "svd_model.pkl")

_, algo = dump.load(model_path)

# Load movie data (for titles)
u_item_path = os.path.join(BASE_DIR, "MovieLens100K_Dataset", "ml-100k", "u.item")
if not os.path.exists(u_item_path) and os.path.exists(os.path.join(BASE_DIR, "u.item")):
    u_item_path = os.path.join(BASE_DIR, "u.item")

movies = pd.read_csv(u_item_path, sep="|", encoding="latin-1", header=None, usecols=[0, 1], names=["movie_id", "title"])
movies.set_index("movie_id", inplace=True)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/recommend', methods=['POST'])
def recommend():
    user_id = int(request.form['user_id'])
    n = int(request.form.get('n', 10))  # default top-10

    # Build recommendation list
    all_movie_ids = movies.index.tolist()
    predictions = [algo.predict(user_id, mid) for mid in all_movie_ids]

    # Sort predictions by estimated rating
    predictions.sort(key=lambda x: x.est, reverse=True)
    
    # Take top-N
    top_n = predictions[:n]
    
    recommendations = [(movies.loc[p.iid]["title"], round(p.est, 2)) for p in top_n]

    return render_template('recommendation.html', user_id=user_id, recommendations=recommendations)
    
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
    
    

