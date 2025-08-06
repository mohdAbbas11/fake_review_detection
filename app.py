import streamlit as st
import pandas as pd
import numpy as np
import pickle
import os
import zipfile
import requests
import json
import joblib
from datetime import datetime
from io import StringIO, BytesIO
# import plotly.express as px
# import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

# Set page config
st.set_page_config(
    page_title="Fake Review Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #1f77b4;
        font-size: 3rem;
        margin-bottom: 2rem;
    }
    .metric-container {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

class FakeReviewDetector:
    def __init__(self):
        self.models = {}
        self.vectorizers = {}
        self.label_encoder = LabelEncoder()
        self.category_encoder = LabelEncoder()
        self.stemmer = PorterStemmer()
        self.feature_columns = ['text_', 'category', 'rating']
        self.models_dir = "saved_models"
        self.ensure_models_directory()
        
    def preprocess_text(self, text):
        """Preprocess text data"""
        if pd.isna(text):
            return ""
        
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # Remove extra whitespaces
        text = ' '.join(text.split())
        
        # Remove stopwords and stem
        stop_words = set(stopwords.words('english'))
        words = text.split()
        words = [self.stemmer.stem(word) for word in words if word not in stop_words]
        
        return ' '.join(words)
    
    def ensure_models_directory(self):
        """Ensure the models directory exists"""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
    
    def save_models(self, trained_models, training_info=None):
        """Save all trained models to disk"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create a session directory
        session_dir = os.path.join(self.models_dir, f"session_{timestamp}")
        os.makedirs(session_dir, exist_ok=True)
        
        saved_models = {}
        
        for model_name, model_data in trained_models.items():
            try:
                # Save model
                model_path = os.path.join(session_dir, f"{model_name}_model.joblib")
                joblib.dump(model_data['model'], model_path)
                
                # Save vectorizer
                vectorizer_path = os.path.join(session_dir, f"{model_name}_vectorizer.joblib")
                joblib.dump(model_data['vectorizer'], vectorizer_path)
                
                # Save encoders
                category_encoder_path = os.path.join(session_dir, f"{model_name}_category_encoder.joblib")
                joblib.dump(self.category_encoder, category_encoder_path)
                
                # Save metadata
                metadata = {
                    'model_name': model_name,
                    'accuracy': model_data['accuracy'],
                    'classification_report': model_data['classification_report'],
                    'feature_info': model_data.get('feature_info', {}),
                    'timestamp': timestamp,
                    'training_info': training_info or {}
                }
                
                metadata_path = os.path.join(session_dir, f"{model_name}_metadata.json")
                with open(metadata_path, 'w') as f:
                    json.dump(metadata, f, indent=2)
                
                saved_models[model_name] = {
                    'model_path': model_path,
                    'vectorizer_path': vectorizer_path,
                    'category_encoder_path': category_encoder_path,
                    'metadata_path': metadata_path,
                    'accuracy': model_data['accuracy']
                }
                
            except Exception as e:
                st.error(f"Error saving model {model_name}: {str(e)}")
        
        # Save session info
        session_info = {
            'timestamp': timestamp,
            'session_dir': session_dir,
            'models_count': len(saved_models),
            'training_info': training_info or {},
            'saved_models': list(saved_models.keys())
        }
        
        session_info_path = os.path.join(session_dir, "session_info.json")
        with open(session_info_path, 'w') as f:
            json.dump(session_info, f, indent=2)
        
        return session_dir, saved_models
    
    def get_saved_sessions(self):
        """Get list of all saved model sessions"""
        sessions = []
        
        if not os.path.exists(self.models_dir):
            return sessions
        
        for session_folder in os.listdir(self.models_dir):
            session_path = os.path.join(self.models_dir, session_folder)
            if os.path.isdir(session_path):
                session_info_path = os.path.join(session_path, "session_info.json")
                if os.path.exists(session_info_path):
                    try:
                        with open(session_info_path, 'r') as f:
                            session_info = json.load(f)
                        session_info['session_folder'] = session_folder
                        session_info['session_path'] = session_path
                        sessions.append(session_info)
                    except Exception as e:
                        st.error(f"Error reading session info: {str(e)}")
        
        # Sort by timestamp (newest first)
        sessions.sort(key=lambda x: x.get('timestamp', ''), reverse=True)
        return sessions
    
    def load_models(self, session_path):
        """Load models from a saved session"""
        loaded_models = {}
        
        session_info_path = os.path.join(session_path, "session_info.json")
        if not os.path.exists(session_info_path):
            raise ValueError("Session info file not found")
        
        with open(session_info_path, 'r') as f:
            session_info = json.load(f)
        
        for model_name in session_info.get('saved_models', []):
            try:
                # Load metadata
                metadata_path = os.path.join(session_path, f"{model_name}_metadata.json")
                with open(metadata_path, 'r') as f:
                    metadata = json.load(f)
                
                # Load model
                model_path = os.path.join(session_path, f"{model_name}_model.joblib")
                model = joblib.load(model_path)
                
                # Load vectorizer
                vectorizer_path = os.path.join(session_path, f"{model_name}_vectorizer.joblib")
                vectorizer = joblib.load(vectorizer_path)
                
                # Load category encoder
                category_encoder_path = os.path.join(session_path, f"{model_name}_category_encoder.joblib")
                category_encoder = joblib.load(category_encoder_path)
                
                # Update the class encoder
                self.category_encoder = category_encoder
                
                loaded_models[model_name] = {
                    'model': model,
                    'vectorizer': vectorizer,
                    'accuracy': metadata['accuracy'],
                    'classification_report': metadata['classification_report'],
                    'feature_info': metadata.get('feature_info', {}),
                    'predictions': [],  # Empty for loaded models
                    'metadata': metadata
                }
                
            except Exception as e:
                st.error(f"Error loading model {model_name}: {str(e)}")
        
        return loaded_models, session_info
    
    def delete_session(self, session_path):
        """Delete a saved model session"""
        try:
            import shutil
            shutil.rmtree(session_path)
            return True
        except Exception as e:
            st.error(f"Error deleting session: {str(e)}")
            return False
    
    def prepare_features(self, df):
        """Prepare features including text, category, and rating"""
        df_processed = df.copy()
        
        # Preprocess text
        df_processed['processed_text'] = df_processed['text_'].apply(self.preprocess_text)
        
        # Encode categories
        if 'category' in df_processed.columns:
            df_processed['category_encoded'] = self.category_encoder.fit_transform(df_processed['category'].fillna('Unknown'))
        else:
            df_processed['category_encoded'] = 0
        
        # Normalize ratings (0-1 scale)
        if 'rating' in df_processed.columns:
            df_processed['rating_normalized'] = df_processed['rating'].fillna(3) / 5.0
        else:
            df_processed['rating_normalized'] = 0.6  # Default to 3/5
        
        return df_processed
    
    def train_models(self, df_train, df_test):
        """Train multiple models with enhanced features"""
        results = {}
        
        # Prepare features
        df_train_processed = self.prepare_features(df_train)
        df_test_processed = self.prepare_features(df_test)
        
        # Initialize models
        models_config = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'SVM': SVC(random_state=42, probability=True),
            'Naive Bayes': MultinomialNB(),
            'Gradient Boosting': GradientBoostingClassifier(random_state=42)
        }
        
        # Initialize vectorizers
        vectorizers_config = {
            'TF-IDF': TfidfVectorizer(max_features=5000, ngram_range=(1, 2)),
            'Count': CountVectorizer(max_features=5000, ngram_range=(1, 2))
        }
        
        progress_bar = st.progress(0)
        status_text = st.empty()
        total_combinations = len(models_config) * len(vectorizers_config)
        current_step = 0
        
        for vec_name, vectorizer in vectorizers_config.items():
            # Vectorize text
            X_train_text = vectorizer.fit_transform(df_train_processed['processed_text'])
            X_test_text = vectorizer.transform(df_test_processed['processed_text'])
            
            # Add additional features
            additional_features_train = df_train_processed[['category_encoded', 'rating_normalized']].values
            additional_features_test = df_test_processed[['category_encoded', 'rating_normalized']].values
            
            # Combine text features with additional features
            from scipy.sparse import hstack
            X_train_combined = hstack([X_train_text, additional_features_train])
            X_test_combined = hstack([X_test_text, additional_features_test])
            
            y_train = df_train['label']
            y_test = df_test['label']
            
            for model_name, model in models_config.items():
                current_step += 1
                status_text.text(f'Training {model_name} with {vec_name}...')
                
                # Train model
                model.fit(X_train_combined, y_train)
                
                # Make predictions
                y_pred = model.predict(X_test_combined)
                
                # Calculate accuracy
                accuracy = accuracy_score(y_test, y_pred)
                
                # Store results
                key = f"{model_name}_{vec_name}"
                results[key] = {
                    'model': model,
                    'vectorizer': vectorizer,
                    'accuracy': accuracy,
                    'predictions': y_pred,
                    'classification_report': classification_report(y_test, y_pred, output_dict=True),
                    'feature_info': {
                        'text_features': X_train_text.shape[1],
                        'additional_features': additional_features_train.shape[1],
                        'total_features': X_train_combined.shape[1]
                    }
                }
                
                progress_bar.progress(current_step / total_combinations)
        
        progress_bar.empty()
        status_text.empty()
        
        return results

@st.cache_data
def download_dataset(dataset_name):
    """Download datasets"""
    datasets = {
        "Amazon Product Reviews": {
            "url": "https://raw.githubusercontent.com/kavgan/sentiment-analysis/master/data/amazon_cells_labelled.txt",
            "separator": "\t",
            "columns": ["text_", "label"]
        },
        "Yelp Reviews": {
            "url": "https://raw.githubusercontent.com/kavgan/sentiment-analysis/master/data/yelp_labelled.txt",
            "separator": "\t",
            "columns": ["text_", "label"]
        },
        "IMDB Reviews": {
            "url": "https://raw.githubusercontent.com/kavgan/sentiment-analysis/master/data/imdb_labelled.txt",
            "separator": "\t",
            "columns": ["text_", "label"]
        }
    }
    
    if dataset_name not in datasets:
        return None
    
    try:
        response = requests.get(datasets[dataset_name]["url"])
        response.raise_for_status()
        
        # Create DataFrame
        lines = response.text.strip().split('\n')
        data = []
        for line in lines:
            parts = line.split(datasets[dataset_name]["separator"])
            if len(parts) >= 2:
                data.append([parts[0].strip(), int(parts[1].strip())])
        
        df = pd.DataFrame(data, columns=datasets[dataset_name]["columns"])
        return df
    except Exception as e:
        st.error(f"Error downloading dataset: {str(e)}")
        return None

def create_sample_dataset():
    """Create a sample dataset for demo purposes with enhanced features"""
    sample_data = {
        'category': [
            'Electronics', 'Beauty', 'Home', 'Electronics', 'Books',
            'Clothing', 'Sports', 'Electronics', 'Home', 'Books'
        ],
        'rating': [
            5, 1, 4, 5, 3,
            4, 5, 1, 4, 5
        ],
        'text_': [
            "This product is amazing! I love it so much. Best purchase ever!",
            "Terrible product. Waste of money. Don't buy this.",
            "Good quality product. Fast delivery. Recommended.",
            "BEST PRODUCT EVER!!! 5 STARS!!! AMAZING!!!",
            "Average product. Nothing special but does the job.",
            "Fake reviews everywhere. This product is mediocre at best.",
            "Excellent customer service. Product quality is top notch.",
            "SCAM! DONT BUY! FAKE COMPANY!",
            "Decent product for the price. Would buy again.",
            "Outstanding quality and fast shipping. Highly recommend!",
        ],
        'label': [1, 0, 1, 0, 1, 1, 1, 0, 1, 0]  # 0: Fake, 1: Real
    }
    return pd.DataFrame(sample_data)

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 Fake Review Detection System</h1>', unsafe_allow_html=True)
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "🏠 Home",
        "📊 Dataset Management", 
        "🤖 Model Training",
        "💾 Model Management",
        "🔮 Prediction",
        "📈 Results Analysis"
    ])
    
    # Initialize session state
    if 'detector' not in st.session_state:
        st.session_state.detector = FakeReviewDetector()
    if 'dataset' not in st.session_state:
        st.session_state.dataset = None
    if 'trained_models' not in st.session_state:
        st.session_state.trained_models = {}
    
    if page == "🏠 Home":
        st.markdown("""
        ## Welcome to the Fake Review Detection System
        
        This application uses machine learning to detect fake reviews in text data. 
        
        ### Features:
        - 📊 **Dataset Management**: Download and manage datasets
        - 🤖 **Model Training**: Train multiple ML models (Logistic Regression, Random Forest, SVM, etc.)
        - 💾 **Model Management**: Save, load, and manage trained models
        - 🔮 **Prediction**: Predict if a review is fake or real
        - 📈 **Analysis**: Visualize results and model performance
        
        ### How to use:
        1. Start by downloading or uploading a dataset
        2. Train multiple models on your data (automatically saved)
        3. Load saved models for future use
        4. Make predictions on new reviews
        5. Analyze the results and model performance
        
        Navigate using the sidebar to get started!
        """)
        
        # Display some stats if models are trained
        if st.session_state.trained_models:
            st.markdown("### Current Models Performance")
            col1, col2, col3 = st.columns(3)
            
            best_model = max(st.session_state.trained_models.items(), 
                           key=lambda x: x[1]['accuracy'])
            
            with col1:
                st.metric("Best Model", best_model[0], f"{best_model[1]['accuracy']:.2%}")
            with col2:
                st.metric("Total Models", len(st.session_state.trained_models))
            with col3:
                avg_acc = np.mean([m['accuracy'] for m in st.session_state.trained_models.values()])
                st.metric("Average Accuracy", f"{avg_acc:.2%}")
    
    elif page == "📊 Dataset Management":
        st.header("Dataset Management")
        
        tab1, tab2, tab3 = st.tabs(["📥 Download Dataset", "📁 Upload Dataset", "👀 View Dataset"])
        
        with tab1:
            st.subheader("Download Predefined Datasets")
            
            dataset_options = ["Sample Dataset", "Amazon Product Reviews", "Yelp Reviews", "IMDB Reviews"]
            selected_dataset = st.selectbox("Select a dataset:", dataset_options)
            
            if st.button("Download Dataset"):
                with st.spinner("Downloading dataset..."):
                    if selected_dataset == "Sample Dataset":
                        df = create_sample_dataset()
                    else:
                        df = download_dataset(selected_dataset)
                    
                    if df is not None:
                        st.session_state.dataset = df
                        st.success(f"Successfully downloaded {selected_dataset}!")
                        st.write(f"Dataset shape: {df.shape}")
                        st.write(df.head())
                    else:
                        st.error("Failed to download dataset.")
        
        with tab2:
            st.subheader("Upload Custom Dataset")
            
            uploaded_file = st.file_uploader(
                "Choose a CSV file", 
                type="csv",
                help="File should contain 'review' and 'label' columns"
            )
            
            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    
                    # Validate columns
                    required_columns = ['text_', 'label']
                    recommended_columns = ['category', 'rating']
                    
                    missing_required = [col for col in required_columns if col not in df.columns]
                    missing_recommended = [col for col in recommended_columns if col not in df.columns]
                    
                    if missing_required:
                        st.error(f"Dataset must contain required columns: {missing_required}")
                        st.info("Current columns: " + ", ".join(df.columns))
                        st.info("Required format: text_, label, category (optional), rating (optional)")
                    else:
                        if missing_recommended:
                            st.warning(f"Missing recommended columns: {missing_recommended}")
                            st.info("These columns will be filled with default values.")
                            # Fill missing columns with defaults
                            if 'category' not in df.columns:
                                df['category'] = 'General'
                            if 'rating' not in df.columns:
                                df['rating'] = 3
                        
                        st.session_state.dataset = df
                        st.success("Dataset uploaded successfully!")
                        st.write(f"Dataset shape: {df.shape}")
                        st.write(df.head())
                        
                except Exception as e:
                    st.error(f"Error reading file: {str(e)}")
        
        with tab3:
            if st.session_state.dataset is not None:
                st.subheader("Dataset Overview")
                df = st.session_state.dataset
                
                col1, col2 = st.columns(2)
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Reviews", len(df))
                    st.metric("Real Reviews", len(df[df['label'] == 1]))
                with col2:
                    st.metric("Fake Reviews", len(df[df['label'] == 0]))
                    st.metric("Balance Ratio", f"{len(df[df['label'] == 1]) / len(df):.2%}")
                with col3:
                    if 'category' in df.columns:
                        st.metric("Categories", df['category'].nunique())
                    if 'rating' in df.columns:
                        st.metric("Avg Rating", f"{df['rating'].mean():.1f}")
                
                # Distribution plots
                col1, col2 = st.columns(2)
                
                with col1:
                    # Label distribution
                    fig, ax = plt.subplots(figsize=(8, 6))
                    values = df['label'].value_counts()
                    labels = ['Fake', 'Real']
                    ax.pie(values, labels=labels, autopct='%1.1f%%', startangle=90)
                    ax.set_title("Review Distribution")
                    st.pyplot(fig)
                    plt.close(fig)
                
                with col2:
                    # Category distribution (if available)
                    if 'category' in df.columns:
                        category_counts = df['category'].value_counts()
                        fig, ax = plt.subplots(figsize=(8, 6))
                        ax.bar(category_counts.index, category_counts.values)
                        ax.set_title("Reviews by Category")
                        ax.set_xlabel("Category")
                        ax.set_ylabel("Count")
                        plt.xticks(rotation=45)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        # Rating distribution (if available)
                        if 'rating' in df.columns:
                            fig, ax = plt.subplots(figsize=(8, 6))
                            ax.hist(df['rating'], bins=5, edgecolor='black', alpha=0.7)
                            ax.set_title("Rating Distribution")
                            ax.set_xlabel("Rating")
                            ax.set_ylabel("Frequency")
                            st.pyplot(fig)
                            plt.close(fig)
                
                # Sample data
                st.subheader("Sample Data")
                st.dataframe(df.sample(min(10, len(df))))
                
                # Download processed dataset
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download Dataset as CSV",
                    data=csv,
                    file_name="review_dataset.csv",
                    mime="text/csv"
                )
            else:
                st.warning("No dataset loaded. Please download or upload a dataset first.")
    
    elif page == "🤖 Model Training":
        st.header("Model Training")
        
        if st.session_state.dataset is None:
            st.warning("Please load a dataset first from the Dataset Management page.")
            return
        
        df = st.session_state.dataset
        
        # Training parameters
        st.subheader("Training Configuration")
        col1, col2 = st.columns(2)
        
        with col1:
            test_size = st.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
        with col2:
            random_state = st.number_input("Random State", 0, 1000, 42)
        
        if st.button("Start Training", type="primary"):
            with st.spinner("Preprocessing data..."):
                # Validate required columns
                if 'text_' not in df.columns:
                    st.error("Dataset must contain 'text_' column for training!")
                    return
                
                # Fill missing columns with defaults if needed
                if 'category' not in df.columns:
                    df['category'] = 'General'
                if 'rating' not in df.columns:
                    df['rating'] = 3
                
                # Split data
                df_train, df_test = train_test_split(
                    df, test_size=test_size, random_state=random_state, stratify=df['label']
                )
            
            st.success("Data preprocessed successfully!")
            
            # Display feature information
            st.info(f"Training with {len(df_train)} samples, Testing with {len(df_test)} samples")
            st.info(f"Features: Text + Category + Rating (Total: ~5000+ features)")
            
            # Train models
            st.subheader("Training Models...")
            results = st.session_state.detector.train_models(df_train, df_test)
            st.session_state.trained_models = results
            
            st.success("All models trained successfully!")
            
            # Save models automatically
            with st.spinner("Saving trained models..."):
                training_info = {
                    'dataset_shape': df.shape,
                    'test_size': test_size,
                    'random_state': random_state,
                    'training_samples': len(df_train),
                    'testing_samples': len(df_test),
                    'categories': df['category'].nunique() if 'category' in df.columns else 0,
                    'avg_rating': df['rating'].mean() if 'rating' in df.columns else 0
                }
                
                session_dir, saved_models = st.session_state.detector.save_models(results, training_info)
                st.success(f"✅ Models saved to: {os.path.basename(session_dir)}")
            
            # Display results
            st.subheader("Training Results")
            
            results_df = pd.DataFrame({
                'Model': list(results.keys()),
                'Accuracy': [results[key]['accuracy'] for key in results.keys()]
            }).sort_values('Accuracy', ascending=False)
            
            st.dataframe(results_df.style.format({'Accuracy': '{:.2%}'}))
            
            # Best model
            best_model_key = results_df.iloc[0]['Model']
            st.success(f"🏆 Best Model: {best_model_key} with {results[best_model_key]['accuracy']:.2%} accuracy")
            
            # Model saving info
            with st.expander("📁 Model Saving Details", expanded=False):
                st.info(f"**Session Directory:** `{os.path.basename(session_dir)}`")
                st.info(f"**Models Saved:** {len(saved_models)}")
                st.info(f"**Best Model:** {best_model_key} ({results[best_model_key]['accuracy']:.2%})")
                
                for model_name, model_info in saved_models.items():
                    st.text(f"✅ {model_name}: {model_info['accuracy']:.2%} accuracy")
    
    elif page == "💾 Model Management":
        st.header("Model Management")
        
        tab1, tab2, tab3 = st.tabs(["📂 Load Models", "📋 Saved Sessions", "🗑️ Delete Sessions"])
        
        with tab1:
            st.subheader("Load Saved Models")
            
            sessions = st.session_state.detector.get_saved_sessions()
            
            if not sessions:
                st.warning("No saved model sessions found. Train some models first!")
                st.info("💡 Go to 'Model Training' to create and automatically save new models.")
            else:
                st.info(f"Found {len(sessions)} saved model sessions")
                
                # Session selection
                session_options = {}
                for session in sessions:
                    timestamp = session.get('timestamp', 'Unknown')
                    models_count = session.get('models_count', 0)
                    session_name = f"Session {timestamp} ({models_count} models)"
                    session_options[session_name] = session
                
                selected_session_name = st.selectbox(
                    "Select a session to load:",
                    options=list(session_options.keys())
                )
                
                if selected_session_name:
                    selected_session = session_options[selected_session_name]
                    
                    # Display session info
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Models", selected_session.get('models_count', 0))
                    with col2:
                        st.metric("Timestamp", selected_session.get('timestamp', 'Unknown'))
                    with col3:
                        training_info = selected_session.get('training_info', {})
                        dataset_shape = training_info.get('dataset_shape', [0, 0])
                        st.metric("Dataset Size", f"{dataset_shape[0]} rows" if dataset_shape else "Unknown")
                    
                    # Show training details
                    if training_info:
                        with st.expander("📊 Training Details", expanded=False):
                            st.json(training_info)
                    
                    # Load button
                    if st.button("🔄 Load This Session", type="primary"):
                        with st.spinner("Loading models..."):
                            try:
                                loaded_models, session_info = st.session_state.detector.load_models(
                                    selected_session['session_path']
                                )
                                
                                if loaded_models:
                                    st.session_state.trained_models = loaded_models
                                    st.success(f"✅ Successfully loaded {len(loaded_models)} models!")
                                    
                                    # Display loaded models
                                    st.subheader("Loaded Models")
                                    
                                    results_df = pd.DataFrame({
                                        'Model': list(loaded_models.keys()),
                                        'Accuracy': [loaded_models[key]['accuracy'] for key in loaded_models.keys()]
                                    }).sort_values('Accuracy', ascending=False)
                                    
                                    st.dataframe(results_df.style.format({'Accuracy': '{:.2%}'}))
                                    
                                    # Best model
                                    best_model_key = results_df.iloc[0]['Model']
                                    st.success(f"🏆 Best Loaded Model: {best_model_key} with {loaded_models[best_model_key]['accuracy']:.2%} accuracy")
                                    
                                    st.info("🚀 Models are now ready for prediction! Go to the Prediction page.")
                                    
                                else:
                                    st.error("No models could be loaded from this session.")
                                    
                            except Exception as e:
                                st.error(f"Error loading models: {str(e)}")
        
        with tab2:
            st.subheader("Saved Model Sessions")
            
            sessions = st.session_state.detector.get_saved_sessions()
            
            if not sessions:
                st.warning("No saved model sessions found.")
            else:
                for i, session in enumerate(sessions):
                    with st.expander(f"📁 Session {session.get('timestamp', 'Unknown')} ({session.get('models_count', 0)} models)", expanded=False):
                        
                        col1, col2 = st.columns(2)
                        with col1:
                            st.write("**Session Info:**")
                            st.write(f"• Timestamp: {session.get('timestamp', 'Unknown')}")
                            st.write(f"• Models: {session.get('models_count', 0)}")
                            st.write(f"• Folder: {session.get('session_folder', 'Unknown')}")
                        
                        with col2:
                            training_info = session.get('training_info', {})
                            if training_info:
                                st.write("**Training Info:**")
                                st.write(f"• Dataset Size: {training_info.get('dataset_shape', 'Unknown')}")
                                st.write(f"• Test Size: {training_info.get('test_size', 'Unknown')}")
                                st.write(f"• Categories: {training_info.get('categories', 'Unknown')}")
                        
                        # Model list
                        saved_models = session.get('saved_models', [])
                        if saved_models:
                            st.write("**Models in this session:**")
                            for model_name in saved_models:
                                st.write(f"• {model_name}")
        
        with tab3:
            st.subheader("Delete Model Sessions")
            
            sessions = st.session_state.detector.get_saved_sessions()
            
            if not sessions:
                st.warning("No saved model sessions to delete.")
            else:
                st.warning("⚠️ Deleting a session will permanently remove all its models and cannot be undone!")
                
                # Session selection for deletion
                delete_options = {}
                for session in sessions:
                    timestamp = session.get('timestamp', 'Unknown')
                    models_count = session.get('models_count', 0)
                    session_name = f"Session {timestamp} ({models_count} models)"
                    delete_options[session_name] = session
                
                selected_delete_session = st.selectbox(
                    "Select a session to delete:",
                    options=list(delete_options.keys()),
                    key="delete_session_select"
                )
                
                if selected_delete_session:
                    session_to_delete = delete_options[selected_delete_session]
                    
                    # Show session details
                    st.write("**Session to be deleted:**")
                    st.write(f"• Timestamp: {session_to_delete.get('timestamp', 'Unknown')}")
                    st.write(f"• Models: {session_to_delete.get('models_count', 0)}")
                    st.write(f"• Models: {', '.join(session_to_delete.get('saved_models', []))}")
                    
                    # Confirmation
                    confirm_delete = st.checkbox("I understand that this action cannot be undone")
                    
                    if confirm_delete:
                        if st.button("🗑️ Delete Session", type="secondary"):
                            if st.session_state.detector.delete_session(session_to_delete['session_path']):
                                st.success("✅ Session deleted successfully!")
                                st.rerun()
                            else:
                                st.error("❌ Failed to delete session.")
    
    elif page == "🔮 Prediction":
        st.header("Review Prediction")
        
        if not st.session_state.trained_models:
            st.warning("Please train models first from the Model Training page.")
            return
        
        # Model selection
        model_names = list(st.session_state.trained_models.keys())
        selected_model = st.selectbox("Select Model:", model_names)
        
        # Input methods
        input_method = st.radio("Input Method:", ["Single Review", "Batch Prediction"])
        
        if input_method == "Single Review":
            review_text = st.text_area(
                "Enter review text:",
                placeholder="Type your review here...",
                height=150
            )
            
            # Additional input fields
            col1, col2 = st.columns(2)
            with col1:
                category = st.selectbox(
                    "Category:", 
                    ['Electronics', 'Beauty', 'Home', 'Books', 'Clothing', 'Sports', 'General'],
                    index=6
                )
            with col2:
                rating = st.slider("Rating:", 1, 5, 3)
            
            if st.button("Predict") and review_text:
                # Create a single-row dataframe for prediction
                pred_data = pd.DataFrame({
                    'text_': [review_text],
                    'category': [category],
                    'rating': [rating],
                    'label': [0]  # Dummy label for processing
                })
                
                # Get model and vectorizer
                model_data = st.session_state.trained_models[selected_model]
                model = model_data['model']
                vectorizer = model_data['vectorizer']
                
                # Process features
                processed_data = st.session_state.detector.prepare_features(pred_data)
                
                # Vectorize text
                text_vector = vectorizer.transform(processed_data['processed_text'])
                
                # Add additional features
                additional_features = processed_data[['category_encoded', 'rating_normalized']].values
                
                # Combine features
                from scipy.sparse import hstack
                combined_features = hstack([text_vector, additional_features])
                
                # Make prediction
                prediction = model.predict(combined_features)[0]
                probability = model.predict_proba(combined_features)[0]
                
                # Display results
                col1, col2 = st.columns(2)
                
                with col1:
                    if prediction == 1:
                        st.success("✅ REAL Review")
                    else:
                        st.error("❌ FAKE Review")
                
                with col2:
                    st.metric("Confidence", f"{max(probability):.2%}")
                
                # Probability breakdown
                prob_df = pd.DataFrame({
                    'Class': ['Fake', 'Real'],
                    'Probability': probability
                })
                
                fig, ax = plt.subplots(figsize=(8, 6))
                ax.bar(prob_df['Class'], prob_df['Probability'], 
                       color=['red', 'green'], alpha=0.7)
                ax.set_title("Prediction Probabilities")
                ax.set_xlabel("Class")
                ax.set_ylabel("Probability")
                ax.set_ylim(0, 1)
                st.pyplot(fig)
                plt.close(fig)
        
        else:  # Batch Prediction
            uploaded_file = st.file_uploader(
                "Upload CSV file with reviews",
                type="csv",
                help="File should contain a 'review' column"
            )
            
            if uploaded_file is not None:
                try:
                    batch_df = pd.read_csv(uploaded_file)
                    
                    # Validate required columns
                    required_cols = ['text_']
                    missing_cols = [col for col in required_cols if col not in batch_df.columns]
                    
                    if missing_cols:
                        st.error(f"File must contain columns: {missing_cols}")
                        st.info("Current columns: " + ", ".join(batch_df.columns))
                        st.info("Required: text_, optional: category, rating")
                    else:
                        # Fill missing columns with defaults
                        if 'category' not in batch_df.columns:
                            batch_df['category'] = 'General'
                        if 'rating' not in batch_df.columns:
                            batch_df['rating'] = 3
                        
                        # Add dummy label for processing
                        batch_df['label'] = 0
                        
                        if st.button("Predict Batch"):
                            with st.spinner("Making predictions..."):
                                # Process features
                                processed_batch = st.session_state.detector.prepare_features(batch_df)
                                
                                # Get model and vectorizer
                                model_data = st.session_state.trained_models[selected_model]
                                model = model_data['model']
                                vectorizer = model_data['vectorizer']
                                
                                # Vectorize text
                                text_vectors = vectorizer.transform(processed_batch['processed_text'])
                                
                                # Add additional features
                                additional_features = processed_batch[['category_encoded', 'rating_normalized']].values
                                
                                # Combine features
                                from scipy.sparse import hstack
                                combined_features = hstack([text_vectors, additional_features])
                                
                                # Make predictions
                                predictions = model.predict(combined_features)
                                probabilities = model.predict_proba(combined_features)
                                
                                # Add results to dataframe
                                batch_df['prediction'] = predictions
                                batch_df['prediction_label'] = batch_df['prediction'].map({0: 'Fake', 1: 'Real'})
                                batch_df['confidence'] = np.max(probabilities, axis=1)
                                
                                # Display results
                                st.success("Batch prediction completed!")
                                
                                col1, col2, col3 = st.columns(3)
                                with col1:
                                    st.metric("Total Reviews", len(batch_df))
                                with col2:
                                    st.metric("Predicted Fake", len(batch_df[batch_df['prediction'] == 0]))
                                with col3:
                                    st.metric("Predicted Real", len(batch_df[batch_df['prediction'] == 1]))
                                
                                # Show results with all relevant columns
                                display_cols = ['text_', 'category', 'rating', 'prediction_label', 'confidence']
                                available_cols = [col for col in display_cols if col in batch_df.columns]
                                st.dataframe(batch_df[available_cols])
                                
                                # Download results
                                csv = batch_df.to_csv(index=False)
                                st.download_button(
                                    label="Download Results",
                                    data=csv,
                                    file_name="batch_predictions.csv",
                                    mime="text/csv"
                                )
                
                except Exception as e:
                    st.error(f"Error processing file: {str(e)}")
    
    elif page == "📈 Results Analysis":
        st.header("Results Analysis")
        
        if not st.session_state.trained_models:
            st.warning("Please train models first from the Model Training page.")
            return
        
        # Model comparison
        st.subheader("Model Performance Comparison")
        
        results_data = []
        for model_name, model_data in st.session_state.trained_models.items():
            report = model_data['classification_report']
            
            # Handle both string and integer keys
            fake_key = '0' if '0' in report else 0
            real_key = '1' if '1' in report else 1
            
            results_data.append({
                'Model': model_name,
                'Accuracy': model_data['accuracy'],
                'Precision (Fake)': report.get(fake_key, {}).get('precision', 0),
                'Recall (Fake)': report.get(fake_key, {}).get('recall', 0),
                'F1-Score (Fake)': report.get(fake_key, {}).get('f1-score', 0),
                'Precision (Real)': report.get(real_key, {}).get('precision', 0),
                'Recall (Real)': report.get(real_key, {}).get('recall', 0),
                'F1-Score (Real)': report.get(real_key, {}).get('f1-score', 0)
            })
        
        results_df = pd.DataFrame(results_data)
        
        # Accuracy comparison
        sorted_df = results_df.sort_values('Accuracy', ascending=True)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(sorted_df['Model'], sorted_df['Accuracy'])
        ax.set_title("Model Accuracy Comparison")
        ax.set_xlabel("Accuracy")
        ax.set_ylabel("Model")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        
        # Detailed metrics
        st.subheader("Detailed Metrics")
        st.dataframe(results_df.style.format({
            col: '{:.3f}' for col in results_df.columns if col != 'Model'
        }))
        
        # Model selection for detailed analysis
        st.subheader("Detailed Model Analysis")
        model_for_analysis = st.selectbox(
            "Select model for detailed analysis:",
            list(st.session_state.trained_models.keys())
        )
        
        if model_for_analysis:
            model_data = st.session_state.trained_models[model_for_analysis]
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Accuracy", f"{model_data['accuracy']:.2%}")
                st.metric("Precision (Overall)", 
                         f"{model_data['classification_report']['weighted avg']['precision']:.3f}")
            
            with col2:
                st.metric("Recall (Overall)", 
                         f"{model_data['classification_report']['weighted avg']['recall']:.3f}")
                st.metric("F1-Score (Overall)", 
                         f"{model_data['classification_report']['weighted avg']['f1-score']:.3f}")
            
            # Classification report
            st.subheader("Classification Report")
            report_df = pd.DataFrame(model_data['classification_report']).T
            st.dataframe(report_df.style.format('{:.3f}'))
        
        # Export results
        st.subheader("Export Results")
        if st.button("Export All Results"):
            # Create a comprehensive results file
            with BytesIO() as buffer:
                with pd.ExcelWriter(buffer, engine='openpyxl') as writer:
                    results_df.to_excel(writer, sheet_name='Model Comparison', index=False)
                    
                    for model_name, model_data in st.session_state.trained_models.items():
                        report_df = pd.DataFrame(model_data['classification_report']).T
                        sheet_name = model_name.replace(' ', '_')[:31]  # Excel sheet name limit
                        report_df.to_excel(writer, sheet_name=sheet_name)
                
                st.download_button(
                    label="Download Complete Results (Excel)",
                    data=buffer.getvalue(),
                    file_name="model_results.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                )

if __name__ == "__main__":
    main()
