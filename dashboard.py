import streamlit as st
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import os

# Load the trained pipeline
pipeline = joblib.load('model/model_lr.joblib')

def main():
    st.title("Sentiment Analysis NLP App")
    st.subheader("Streamlit Projects")

    # Add sidebar with 3 menu options
    menu = ["Home", "Dataset & Analysis", "KMeans Clustering", "About"]
    choice = st.sidebar.selectbox("Menu", menu)

    if choice == "Home":
        st.subheader("Home")
        with st.form("nlpForm"):
            raw_text = st.text_area("Enter Text Here")
            submit_button = st.form_submit_button(label='Analyze')

        # Layout
        col1, col2 = st.columns(2)
        if submit_button:
            with col1:
                st.info("Results")
                # Predict sentiment of the entire text using the pipeline
                sentiment = pipeline.predict([raw_text])[0]
                st.write(f"Predicted Sentiment: {sentiment}")

                # Emoji based on prediction
                if sentiment == "positive":
                    st.markdown("# Positive 😃")
                elif sentiment == "negative":
                    st.markdown("# Negative 😡")
                else:
                    st.markdown("# Neutral 😐")

            with col2:
                st.info("Token Sentiment")
                # Analyze sentiment for individual tokens
                token_sentiments = analyze_token_sentiment(raw_text, pipeline)
                st.write(token_sentiments)

    elif choice == "Dataset & Analysis":
        st.subheader("Dataset & Sentiment Analysis")

        # Load dataset - cek berbagai kemungkinan lokasi file
        dataset_path = None
        possible_paths = [
            'data/timothy_anugrah_clean.csv',
            'timothy_anugrah_clean.csv',
            'data/timothy_anugrah_predicted.csv',
            'timothy_anugrah_predicted.csv'
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                dataset_path = path
                break
        
        if dataset_path is None:
            st.error("❌ File dataset tidak ditemukan!")
            st.write("File yang dicari:")
            for path in possible_paths:
                st.write(f"  - {path}")
            return
        
        data = pd.read_csv(dataset_path)

        # Display dataset
        st.write("### Dataset")
        st.dataframe(data)

        # Count sentiment distribution (jika ada kolom sentiment)
        if 'sentiment' in data.columns:
            sentiment_counts = data['sentiment'].value_counts()
            st.write("### Distribusi Sentimen")
            st.bar_chart(sentiment_counts)

            # Display number of positive, negative, and neutral sentiments
            st.write("#### Jumlah Sentiment")
            st.write(sentiment_counts)
        else:
            st.warning("⚠️ Kolom 'sentiment' tidak tersedia di dataset")

        # Generate Word Cloud
        if 'full_text' in data.columns:
            st.write("### Word Cloud")
            generate_wordcloud(data)

            # Plot top frequent words
            st.write("### Most Frequent Words")
            plot_top_words(data)
        else:
            st.error("❌ Kolom 'full_text' tidak ditemukan di dataset")

    elif choice == "KMeans Clustering":
        st.subheader("KMeans Clustering Analysis")

        # Load dataset - cek berbagai kemungkinan lokasi file
        dataset_path = None
        possible_paths = [
            'data/timothy_anugrah_predict.csv',
            'data/timothy_anugrah_predicted.csv',
            'timothy_anugrah_predicted.csv',
            'data/timothy_anugrah_clean.csv',
            'timothy_anugrah_clean.csv'
        ]
        
        for path in possible_paths:
            if os.path.exists(path):
                dataset_path = path
                break
        
        if dataset_path is None:
            st.error("❌ File dataset tidak ditemukan!")
            st.write("File yang dicari:")
            for path in possible_paths:
                st.write(f"  - {path}")
            return
        
        data = pd.read_csv(dataset_path)

        # Check if full_text column exists
        if 'full_text' not in data.columns:
            st.error("❌ Kolom 'full_text' tidak ditemukan di dataset")
            st.write(f"Kolom yang tersedia: {data.columns.tolist()}")
            return

        # Convert text data to list
        text_data = data['full_text'].astype(str).tolist()

        # Vectorization
        vectorizer = TfidfVectorizer(max_features=1000)
        X = vectorizer.fit_transform(text_data)

        # KMeans clustering
        true_k = 8
        model = KMeans(n_clusters=true_k, init='k-means++', max_iter=100, n_init=1, random_state=42)
        model.fit(X)

        # Display clusters
        order_centroids = model.cluster_centers_.argsort()[:, ::-1]
        terms = vectorizer.get_feature_names_out()
        cluster_info = ""
        for i in range(true_k):
            cluster_info += f"Cluster {i}: " + ', '.join([terms[ind] for ind in order_centroids[i, :10]]) + "\n"
        st.write("### Cluster Terms")
        st.text(cluster_info)

        # Silhouette Score
        from sklearn.metrics import silhouette_score
        score = silhouette_score(X, model.labels_)
        st.write(f"### Silhouette Score: {score:.2f}")

        # PCA for 2D visualization
        pca = PCA(n_components=2, random_state=0)
        reduced_features = pca.fit_transform(X.toarray())
        reduced_cluster_centers = pca.transform(model.cluster_centers_)

        # Plotting the clusters
        fig, ax = plt.subplots(figsize=(10, 6))
        scatter = ax.scatter(reduced_features[:, 0], reduced_features[:, 1], c=model.labels_, cmap='viridis', alpha=0.6)
        ax.scatter(reduced_cluster_centers[:, 0], reduced_cluster_centers[:, 1], marker='x', s=150, c='red', label='Centroids')
        ax.set_title('KMeans Clustering Visualization')
        ax.set_xlabel('PCA Component 1')
        ax.set_ylabel('PCA Component 2')
        plt.colorbar(scatter, ax=ax)
        ax.legend()
        st.pyplot(fig)
        plt.close()

    else:
        st.subheader("About")
        st.write("This is a simple sentiment analysis app built using Streamlit.")
        st.write("Created by: Timothy Anugrah")

# Word Cloud function
def generate_wordcloud(data):
    try:
        # Combine the full_text column into one large string
        data_text = ' '.join(data['full_text'].astype(str).tolist())

        # Generate word cloud
        wc = WordCloud(background_color='white', max_words=500, width=800, height=400).generate(data_text)

        # Display the word cloud
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(wc, interpolation='bilinear')
        ax.axis('off')
        st.pyplot(fig)
        plt.close()
    except Exception as e:
        st.error(f"Error generating word cloud: {e}")

# Function to plot top frequent words
def plot_top_words(data):
    try:
        text = ' '.join(data['full_text'].astype(str).tolist())
        words = text.split()
        word_counts = Counter(words)
        top_words = word_counts.most_common(12)
        
        if len(top_words) == 0:
            st.warning("Tidak ada kata yang ditemukan")
            return
        
        words, counts = zip(*top_words)

        colors = plt.cm.Paired(range(len(words)))
        fig, ax = plt.subplots(figsize=(10, 6))
        bars = ax.bar(words, counts, color=colors)
        ax.set_xlabel('Kata')
        ax.set_ylabel('Frekuensi')
        ax.set_title('Kata yang sering muncul')
        plt.xticks(rotation=45)
        
        for bar, num in zip(bars, counts):
            ax.text(bar.get_x() + bar.get_width() / 2, num + 1, str(num), fontsize=12, color='black', ha='center')

        st.pyplot(fig)
        plt.close()
    except Exception as e:
        st.error(f"Error plotting top words: {e}")

def analyze_token_sentiment(docx, pipeline):
    pos_list = []
    neg_list = []
    neu_list = []

    for word in docx.split():
        try:
            # Predict sentiment for each token using the trained pipeline
            prediction = pipeline.predict([word])[0]

            # Check if the pipeline supports predict_proba
            if hasattr(pipeline, 'predict_proba'):
                proba = pipeline.predict_proba([word])
                proba_max = proba.max()  # Get the highest probability
            else:
                proba_max = None  # If predict_proba is not available, return None

            if prediction == 'positive':
                pos_list.append([word, proba_max])
            elif prediction == 'negative':
                neg_list.append([word, proba_max])
            else:
                neu_list.append(word)
        except:
            neu_list.append(word)
    
    result = {
        'positives': pos_list,
        'negatives': neg_list,
        'neutral': neu_list,
    }
    return result

if __name__ == '__main__':
    main()