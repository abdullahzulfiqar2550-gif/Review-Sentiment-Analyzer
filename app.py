import re
import os
import pickle

import streamlit as st
import pandas as pd
import mysql.connector
from mysql.connector import Error

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import nltk

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

MODEL_FILE = "model.pkl"
DATASET    = "reviews_dataset.csv"

def preprocess(text: str) -> str:
    text   = re.sub("[^a-zA-Z0-9]", " ", text)
    text   = text.lower().split()
    lm     = WordNetLemmatizer()
    stops  = stopwords.words("english")
    stops.remove("not")
    text   = [lm.lemmatize(w) for w in text if w not in set(stops)]
    return " ".join(text)


@st.cache_resource(show_spinner="Training model on 20000 reviews(first run only)")
def load_model():
    if os.path.exists(MODEL_FILE):
        with open(MODEL_FILE, "rb") as f:
            cv, clf, acc = pickle.load(f)
        return cv, clf, acc

    df      = pd.read_csv(DATASET)
    corpus  = [preprocess(r) for r in df["review"]]
    y       = df["rating"].values

    cv      = CountVectorizer()
    X       = cv.fit_transform(corpus).toarray()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=3)

    clf = LogisticRegression(max_iter=300)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))

    with open(MODEL_FILE, "wb") as f:
        pickle.dump((cv, clf, acc), f)

    return cv, clf, acc



def predict_rating(review: str, cv, clf) -> int:
    cleaned = preprocess(review)
    vec     = cv.transform([cleaned]).toarray()
    return int(clf.predict(vec)[0])

def stars(n: int) -> str:
    return "⭐" * n + "☆" * (5 - n)


def get_connection():
    return mysql.connector.connect(host="mysql", user="root", password="root123", database="review_db")

@st.cache_resource
def init_db():
    con = mysql.connector.connect(host="mysql", user="root", password="root123")
    cur = con.cursor()
    cur.execute("CREATE DATABASE IF NOT EXISTS review_db")
    cur.close()
    con.close()

    con = get_connection()
    cur = con.cursor()
    cur.execute("""
        CREATE TABLE IF NOT EXISTS reviews (
            id          INT AUTO_INCREMENT PRIMARY KEY,
            name        VARCHAR(100),
            review      TEXT,
            rating      INT,
            submitted   TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
    con.commit()
    cur.close()
    con.close()


st.set_page_config(page_title="Review Sentiment Analyser")
st.title("Review Sentiment Analyser")

init_db()
cv, clf, acc = load_model()

st.info(f"Model accuracy on test set: **{acc * 100:.1f}%**")

menu = st.sidebar.selectbox("Menu", ["Submit Review", "View All Reviews", "Search Reviews"])


if menu == "Submit Review":
    st.subheader("Submit a Review")
    name   = st.text_input("Your Name")
    review = st.text_area("Write your review here", height=150)

    if st.button("Analyse & Save"):
        if not name.strip():
            st.warning("Please enter your name.")
        elif len(review.strip()) < 5:
            st.warning("Review is too short")
        else:
            rating = predict_rating(review, cv, clf)
            st.success(f"Predicted Rating: {stars(rating)}  ({rating}/5)")

            con = get_connection()
            cur = con.cursor()
            cur.execute("INSERT INTO reviews (name, review, rating) VALUES (%s, %s, %s)",(name.strip(), review.strip(), rating))
            con.commit()
            cur.close()
            con.close()
            st.success("Review saved to database")


elif menu == "View All Reviews":
    st.subheader("All Reviews")
    con = get_connection()
    df  = pd.read_sql("SELECT id, name, review, rating, submitted FROM reviews ORDER BY id DESC", con)
    con.close()

    if df.empty:
        st.info("No reviews yet")
    else:
        df["Stars"] = df["rating"].apply(stars)
        st.dataframe(df[["id", "name", "review", "Stars", "submitted"]], use_container_width=True)
        avg = df["rating"].mean()
        st.metric("Average Rating", f"{avg:.2f} / 5")


elif menu == "Search Reviews":
    st.subheader("Search Reviews")
    keyword = st.text_input("Search by name or keyword in review")

    if st.button("Search"):
        if not keyword.strip():
            st.warning("Enter a search term")
        else:
            con = get_connection()
            cur = con.cursor()
            q   = f"%{keyword.strip()}%"
            cur.execute("SELECT id, name, review, rating, submitted FROM reviews WHERE name LIKE %s OR review LIKE %s",(q, q))
            rows = cur.fetchall()
            cur.close()
            con.close()

            if rows:
                df = pd.DataFrame(rows, columns=["ID", "Name", "Review", "Rating", "Submitted"])
                df["Stars"] = df["Rating"].apply(stars)
                st.dataframe(df[["ID", "Name", "Review", "Stars", "Submitted"]], use_container_width=True)
            else:
                st.info("No matching reviews found")
