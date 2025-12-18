🎬📚 Movie & Book Recommendation System

A content-based recommendation system that suggests movies and books using similarity metrics on user ratings and metadata. Built with Python and standard data science libraries, this project demonstrates practical recommender-system logic used in real-world platforms.

🚀 Features

Movie recommendation based on similarity scores

Book recommendation using rating patterns

Efficient handling of large datasets (without pushing them to GitHub)

Clean, modular Python implementation

Easy to extend with collaborative filtering or ML models

🛠 Tech Stack

Language: Python

Libraries: pandas, numpy, scikit-learn

Dataset: MovieLens 25M + books dataset (external)

📂 Project Structure
├── main.py
├── books.csv
├── movies.csv
├── ml-25m/        # Dataset directory (ignored in git)
├── .gitignore
└── README.md

📊 Dataset

This project uses the MovieLens 25M dataset, which is too large for GitHub.

🔗 Download from:

https://grouplens.org/datasets/movielens/25m/

After downloading, extract and place the files inside:

ml-25m/


Required files:

ratings.csv

movies.csv

genome-scores.csv (optional)

genome-tags.csv (optional)

▶️ How to Run

Clone the repository:

git clone https://github.com/saiyam097/Movie-Book-recommending-system.git
cd Movie-Book-recommending-system


Install dependencies:

pip install pandas numpy scikit-learn


Run the project:

python main.py

🧠 How It Works (High Level)

Converts ratings and metadata into numerical vectors

Computes similarity using cosine similarity

Recommends top-N items based on closest matches

🧩 Future Improvements

Collaborative filtering using matrix factorization

User-based recommendation

Web interface using Flask or FastAPI

Model persistence and optimization

👤 Author

Saiyam Srivastava
B.Tech CSE | Full-Stack & ML Enthusiast
GitHub: https://github.com/saiyam097

⭐ If you like this project

Drop a star — it helps more than you think 🌟
