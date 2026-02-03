# app.py
import pandas as pd
import numpy as np
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from textblob import TextBlob
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors

#Page_config
st.set_page_config(page_title="Hotel Feedback Dashboard", layout="wide")

# CSV File loader
@st.cache_data
def load_data(path):
    return pd.read_csv(path)

DATA_PATH = "./hotel_reviews_200plus.csv"
df = load_data(DATA_PATH)

required_cols = {"dish", "platform", "rating", "review"}
if not required_cols.issubset(df.columns):
    st.error(f"CSV must contain columns: {required_cols}")
    st.stop()

# SENTIMENT ANALYSIS
def get_sentiment(text):
    polarity = TextBlob(text).sentiment.polarity
    if polarity > 0.1:
        return "POSITIVE"
    elif polarity < -0.1:
        return "NEGATIVE"
    else:
        return "NEUTRAL"

df["sentiment"] = df["review"].astype(str).apply(get_sentiment)


# PLATFORM SUMMARY
platform_summary = (
    df.groupby(["platform", "sentiment"])
    .size()
    .unstack(fill_value=0)
)

# NEGATIVE KEYWORD EXTRACTION
negative_reviews = df[df["sentiment"] == "NEGATIVE"]["review"].astype(str)

if len(negative_reviews) > 0:
    vectorizer = CountVectorizer(stop_words="english", max_features=20)
    X = vectorizer.fit_transform(negative_reviews)
    keyword_counts = X.toarray().sum(axis=0)
    keyword_freq = pd.DataFrame({
        "Keyword": vectorizer.get_feature_names_out(),
        "Count": keyword_counts
    }).sort_values(by="Count", ascending=False)
else:
    keyword_freq = pd.DataFrame(columns=["Keyword", "Count"])


dish_platform_summary = (
    df.groupby(["dish", "platform", "sentiment"])
    .size()
    .unstack(fill_value=0)
)

# Summarize option
total_reviews = len(df)
neg_online = df[(df["platform"] == "Online") & (df["sentiment"] == "NEGATIVE")].shape[0]
neg_offline = df[(df["platform"] == "Offline") & (df["sentiment"] == "NEGATIVE")].shape[0]
top_issue = keyword_freq.iloc[0]["Keyword"] if not keyword_freq.empty else "No dominant issue"

summary_text = f"""
Total reviews analyzed: {total_reviews}

Online negative reviews: {neg_online}
Offline negative reviews: {neg_offline}

Key Insight:
Online feedback has significantly higher negative sentiment than offline.

Primary Complaint Driver:
{top_issue}

Action:
Improve delivery time, packaging quality, and temperature retention for online orders.
"""

def generate_pdf(summary, platform_df, keyword_df, dish_df):
    file_path = "Hotel_Feedback_Report.pdf"
    doc = SimpleDocTemplate(file_path, pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>Hotel Feedback Analysis Report</b>", styles["Title"]))
    story.append(Spacer(1, 12))

    story.append(Paragraph("<b>Executive Summary</b>", styles["Heading2"]))
    for line in summary.split("\n"):
        story.append(Paragraph(line, styles["Normal"]))
    story.append(Spacer(1, 12))

    def add_table(title, dataframe):
        story.append(Paragraph(f"<b>{title}</b>", styles["Heading2"]))
        data = [list(dataframe.reset_index().columns)] + dataframe.reset_index().values.tolist()
        table = Table(data, repeatRows=1)
        table.setStyle(TableStyle([
            ("BACKGROUND", (0,0), (-1,0), colors.grey),
            ("GRID", (0,0), (-1,-1), 0.5, colors.black),
            ("FONT", (0,0), (-1,0), "Helvetica-Bold")
        ]))
        story.append(table)
        story.append(Spacer(1, 12))

    add_table("Platform-wise Sentiment Summary", platform_df)
    if not keyword_df.empty:
        add_table("Top Complaint Keywords", keyword_df.head(10))
    add_table("Dish vs Platform Sentiment", dish_df)

    doc.build(story)
    return file_path


# Dashboard Layout by streamlit module
st.title("🍽️ Hotel Feedback Analysis Dashboard")

col1, col2 = st.columns(2)
with col1:
    st.subheader("Overall Sentiment")
    st.bar_chart(df["sentiment"].value_counts())
with col2:
    st.subheader("Platform-wise Sentiment")
    st.bar_chart(platform_summary)

st.subheader("Top Complaint Keywords")
st.dataframe(keyword_freq, use_container_width=True)

st.subheader("Dish vs Platform Analysis")
st.dataframe(dish_platform_summary, use_container_width=True)

st.subheader("Executive Summary")
st.success(summary_text)

# PDF download button
if st.button("📄 Download PDF Report"):
    pdf_path = generate_pdf(summary_text, platform_summary, keyword_freq, dish_platform_summary)
    with open(pdf_path, "rb") as f:
        st.download_button(
            label="Download Report",
            data=f,
            file_name="Hotel_Feedback_Report.pdf",
            mime="application/pdf"
        )
