# 🎬 Collaborative Filtering Movie Recommender System

A web-based Movie Recommendation System built with **Flask**, **scikit-surprise (SVD - Singular Value Decomposition)**, and the **MovieLens 100K Dataset**.

---

## 🚀 Features

- **Personalized Recommendations:** Predicts ratings for movies a user hasn't seen and ranks them by estimated score.
- **Collaborative Filtering:** Uses matrix factorization (SVD) trained on 100,000 user ratings.
- **Interactive Web Interface:** Clean and responsive UI built with Flask and Jinja2 templates.
- **Production Ready:** Configured with `Procfile` and `requirements.txt` for one-click deployment to cloud platforms like Render or Railway.

---

## 📁 Project Structure

```
├── MovieLens100K_Dataset/
│   └── ml-100k/             # MovieLens 100k raw data (u.data, u.item, etc.)
├── static/
│   └── style.css            # Custom CSS styling
├── templates/
│   ├── index.html           # Home page with user input form
│   └── recommendation.html  # Recommendations results table
├── app.py                   # Flask backend and recommendation logic
├── MRS_collaborative.ipynb  # Exploratory Data Analysis & SVD model training
├── svd_model                # Trained Surprise SVD model dump
├── requirements.txt         # Project dependencies
├── Procfile                 # Production WSGI process definition (for Render/Railway)
└── README.md                # Documentation
```

---

## 🛠️ Local Setup & Run

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. Create and activate a virtual environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
> **Note:** `scikit-surprise` requires NumPy `< 2.0.0`.
```bash
pip install -r requirements.txt
```

### 4. Run the application
```bash
python app.py
```
Open [http://127.0.0.1:5000](http://127.0.0.1:5000) in your browser.

---

## 🌐 Deployment (Render.com)

1. Push your repository to **GitHub**.
2. Go to [Render Dashboard](https://dashboard.render.com/) and click **New +** -> **Web Service**.
3. Connect your GitHub repository.
4. Set the following settings:
   - **Environment:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app`
5. Click **Deploy Web Service**.
