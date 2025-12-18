# main.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from thefuzz import process

# ---------- Config ----------
TOP_K = 10
FUZZY_THRESHOLD = 60

print("🔥 ReccoMaster Starting...")

# ---------- LOAD MOVIES ----------
print("📂 Loading MOVIES CSV...")
movies = pd.read_csv("movies.csv")
movies["title"] = movies["title"].fillna("")
movies["genres"] = movies["genres"].fillna("")
movies["combined"] = movies["genres"] + " " + movies["title"]
print("✔ Movies loaded:", len(movies))

# MovieLens genre list
GENRES = [
    "action", "adventure", "animation", "children", "comedy",
    "crime", "documentary", "drama", "fantasy", "film-noir",
    "horror", "musical", "mystery", "romance", "sci-fi",
    "thriller", "war", "western"
]

print("🔄 Vectorizing movie data...")
movie_tfidf = TfidfVectorizer(stop_words="english")
movie_vectors = movie_tfidf.fit_transform(movies["combined"])
print("✔ Movie vectors ready")

# ---------- LOAD BOOKS ----------
print("\n📚 Loading BOOKS CSV...")
books = pd.read_csv("books.csv", on_bad_lines='skip', escapechar='\\')

for col in ["title", "authors", "description", "genres"]:
    if col not in books.columns:
        books[col] = ""
    else:
        books[col] = books[col].fillna("")

books["combined"] = books["genres"] + " " + books["authors"] + " " + books["description"]
print("✔ Books loaded:", len(books))

print("🔄 Vectorizing book data...")
book_tfidf = TfidfVectorizer(stop_words="english")
book_vectors = book_tfidf.fit_transform(books["combined"])
print("✔ Book vectors ready\n")


# ---------- UTIL ----------
def format_list(items):
    return "\n".join([f"{i+1}. {item}" for i, item in enumerate(items)]) if items else "No results."


def get_closest_title(user_input, titles):
    best = process.extractOne(user_input, titles)
    if not best:
        return None, 0
    return best[0], best[1]


# ---------- MOVIE RECOMMENDER ----------
def recommend_movie(raw_input):
    user = raw_input.strip().lower()

    # AUTO GENRE DETECTION (smart)
    cleaned = user.replace("-", "").replace(" ", "")
    for g in GENRES:
        if g.replace("-", "") in cleaned:
            filtered = movies[movies["genres"].str.lower().str.contains(g)]
            if filtered.empty:
                return f"No movies found for genre '{g}'."
            return format_list(filtered["title"].head(TOP_K).tolist())

    # Explicit genre: "genre: action"
    if user.startswith("genre:"):
        g = user.split(":", 1)[1].strip().lower()
        filtered = movies[movies["genres"].str.lower().str.contains(g)]
        return format_list(filtered["title"].head(TOP_K).tolist()) if not filtered.empty else f"No movies found for genre '{g}'."

    # Keyword search
    if user.startswith("keyword:"):
        q = user.split(":", 1)[1].strip()
        qvec = movie_tfidf.transform([q])
        sims = cosine_similarity(qvec, movie_vectors).flatten()
        idxs = sims.argsort()[::-1][:TOP_K]
        return format_list(movies.iloc[idxs]["title"].tolist())

    # Fuzzy title matching
    titles = movies["title"].tolist()
    best_match, score = get_closest_title(raw_input, titles)

    if best_match and score >= FUZZY_THRESHOLD:
        print(f"Searching for: {best_match} (score: {score})")
        idx = movies[movies["title"] == best_match].index[0]
        sim_scores = cosine_similarity(movie_vectors[idx], movie_vectors).flatten()
        idxs = sim_scores.argsort()[::-1][1:TOP_K+1]
        return format_list(movies.iloc[idxs]["title"].tolist())

    # Free text fallback
    qvec = movie_tfidf.transform([raw_input])
    sims = cosine_similarity(qvec, movie_vectors).flatten()
    idxs = sims.argsort()[::-1][:TOP_K]

    if sims[idxs[0]] < 0.05:
        return "Movie not found in database."

    return format_list(movies.iloc[idxs]["title"].tolist())


# ---------- BOOK RECOMMENDER ----------
def recommend_book(raw_input):
    user = raw_input.strip().lower()

    # Extract book genres automatically
    BOOK_GENRES = set()
    for g in books["genres"]:
        if isinstance(g, str):
            for p in g.lower().replace("-", " ").split():
                if len(p) > 3:
                    BOOK_GENRES.add(p)

    # AUTO GENRE DETECTION
    cleaned = user.replace("-", "").replace(" ", "")
    for g in BOOK_GENRES:
        if g in cleaned:
            filtered = books[books["genres"].str.lower().str.contains(g)]
            return format_list(filtered["title"].head(TOP_K).tolist())

    # Explicit genre search
    if user.startswith("genre:"):
        g = user.split(":", 1)[1].strip().lower()
        filtered = books[books["genres"].str.lower().str.contains(g)]
        return format_list(filtered["title"].head(TOP_K).tolist()) if not filtered.empty else f"No books for genre '{g}'."

    # Explicit keyword search
    if user.startswith("keyword:"):
        q = user.split(":", 1)[1].strip()
        qvec = book_tfidf.transform([q])
        sims = cosine_similarity(qvec, book_vectors).flatten()
        idxs = sims.argsort()[::-1][:TOP_K]
        return format_list(books.iloc[idxs]["title"].tolist())

    # Fuzzy title matching
    titles = books["title"].tolist()
    best_match, score = get_closest_title(raw_input, titles)

    if best_match and score >= FUZZY_THRESHOLD:
        print(f"Searching for: {best_match} (score: {score})")
        idx = books[books["title"] == best_match].index[0]
        sim_scores = cosine_similarity(book_vectors[idx], book_vectors).flatten()
        idxs = sim_scores.argsort()[::-1][1:TOP_K+1]
        return format_list(books.iloc[idxs]["title"].tolist())

    # Free text fallback
    qvec = book_tfidf.transform([raw_input])
    sims = cosine_similarity(qvec, book_vectors).flatten()
    idxs = sims.argsort()[::-1][:TOP_K]
    if sims[idxs[0]] < 0.03:
        return "Book not found in database."
    return format_list(books.iloc[idxs]["title"].tolist())


# ---------- CLI ----------
print("🚀 ReccoMaster READY!")
print("Search anything: titles, genres, keywords.")
print("Example:")
print(" - harry potter")
print(" - genre: sci-fi")
print(" - keyword: space travel")
print("Type 'exit' to quit.\n")

while True:
    user = input("Enter: ").strip()
    if not user:
        continue
    if user.lower() == "exit":
        print("👋 Goodbye bro!")
        break

    print("\n🎬 Movies:")
    print(recommend_movie(user))

    print("\n📚 Books:")
    print(recommend_book(user))

    print("\n" + "-" * 50 + "\n")
