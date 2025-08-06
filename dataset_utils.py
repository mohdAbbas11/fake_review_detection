import pandas as pd
import requests
import zipfile
import os
from io import BytesIO, StringIO
import numpy as np

class DatasetDownloader:
    """Utility class for downloading various fake review datasets"""
    
    def __init__(self):
        self.datasets = {
            "amazon_reviews": {
                "name": "Amazon Product Reviews",
                "url": "https://raw.githubusercontent.com/nlp-with-transformers/notebooks/main/data/amazon_reviews_sample.csv",
                "format": "csv",
                "separator": ",",
                "columns": ["review", "label"],
                "description": "Amazon product reviews labeled as positive (1) or negative (0)"
            },
            "yelp_reviews": {
                "name": "Yelp Restaurant Reviews",
                "url": "https://raw.githubusercontent.com/kavgan/sentiment-analysis/master/data/yelp_labelled.txt",
                "format": "txt",
                "separator": "\t",
                "columns": ["review", "label"],
                "description": "Yelp restaurant reviews labeled as positive (1) or negative (0)"
            },
            "imdb_reviews": {
                "name": "IMDB Movie Reviews",
                "url": "https://raw.githubusercontent.com/kavgan/sentiment-analysis/master/data/imdb_labelled.txt",
                "format": "txt",
                "separator": "\t",
                "columns": ["review", "label"],
                "description": "IMDB movie reviews labeled as positive (1) or negative (0)"
            },
            "movie_reviews": {
                "name": "Movie Reviews Dataset",
                "url": "https://raw.githubusercontent.com/kavgan/sentiment-analysis/master/data/amazon_cells_labelled.txt",
                "format": "txt",
                "separator": "\t",
                "columns": ["review", "label"],
                "description": "Movie reviews labeled as positive (1) or negative (0)"
            }
        }
    
    def list_available_datasets(self):
        """List all available datasets"""
        print("Available Datasets:")
        print("-" * 50)
        for key, info in self.datasets.items():
            print(f"Key: {key}")
            print(f"Name: {info['name']}")
            print(f"Description: {info['description']}")
            print(f"Format: {info['format']}")
            print("-" * 50)
    
    def download_dataset(self, dataset_key, save_path=None):
        """Download a specific dataset"""
        if dataset_key not in self.datasets:
            raise ValueError(f"Dataset '{dataset_key}' not found. Available datasets: {list(self.datasets.keys())}")
        
        dataset_info = self.datasets[dataset_key]
        
        try:
            print(f"Downloading {dataset_info['name']}...")
            response = requests.get(dataset_info['url'])
            response.raise_for_status()
            
            if dataset_info['format'] == 'txt':
                # Parse text file
                lines = response.text.strip().split('\n')
                data = []
                for line in lines:
                    parts = line.split(dataset_info['separator'])
                    if len(parts) >= len(dataset_info['columns']):
                        row = [parts[i].strip() for i in range(len(dataset_info['columns']))]
                        data.append(row)
                
                df = pd.DataFrame(data, columns=dataset_info['columns'])
                
                # Convert label column to numeric if needed
                if 'label' in df.columns:
                    df['label'] = pd.to_numeric(df['label'], errors='coerce')
                elif 'fraudulent' in df.columns:
                    # For job postings dataset
                    df['label'] = df['fraudulent'].astype(int)
                    df = df.rename(columns={'description': 'review'})
                    df = df[['review', 'label']]
                
            else:  # csv format
                df = pd.read_csv(StringIO(response.text))
                
                # Standardize columns for job postings dataset
                if dataset_key == "fake_job_postings":
                    if 'description' in df.columns and 'fraudulent' in df.columns:
                        df['label'] = df['fraudulent'].astype(int)
                        df = df.rename(columns={'description': 'review'})
                        df = df[['review', 'label']].dropna()
            
            # Clean the data
            df = df.dropna()
            df = df[df['review'].str.len() > 10]  # Remove very short reviews
            
            if save_path:
                df.to_csv(save_path, index=False)
                print(f"Dataset saved to {save_path}")
            
            print(f"Successfully downloaded {dataset_info['name']}")
            print(f"Dataset shape: {df.shape}")
            print(f"Label distribution:\n{df['label'].value_counts()}")
            
            return df
            
        except Exception as e:
            print(f"Error downloading dataset: {str(e)}")
            return None
    
    def create_synthetic_dataset(self, size=1000, noise_level=0.1):
        """Create a synthetic fake review dataset for testing with enhanced features"""
        np.random.seed(42)
        
        # Categories and their typical products
        categories = ['Electronics', 'Beauty', 'Home', 'Books', 'Clothing', 'Sports', 'Automotive', 'Health']
        
        # Real review patterns by category
        real_patterns = {
            'Electronics': [
                "Great device, works perfectly as advertised",
                "Good battery life and fast performance",
                "Excellent build quality, worth the price",
                "Easy to use, good value for money"
            ],
            'Beauty': [
                "Love this product, makes my skin feel amazing",
                "Great quality, lasts all day",
                "Perfect color match, highly recommend",
                "Gentle on skin, great results"
            ],
            'Home': [
                "Perfect for my home, good quality materials",
                "Easy to assemble, looks great",
                "Sturdy and functional, great purchase",
                "Good size and fits perfectly in my space"
            ],
            'Books': [
                "Excellent read, very informative",
                "Great story, couldn't put it down",
                "Well written, learned a lot",
                "Engaging content, highly recommend"
            ],
            'default': [
                "Good product, satisfied with purchase",
                "Quality item, works as expected",
                "Great value, would buy again",
                "Exactly what I needed, good quality"
            ]
        }
        
        # Fake review patterns (overly enthusiastic or negative)
        fake_patterns = [
            "AMAZING!!! BEST PRODUCT EVER!!! 5 STARS!!! LIFE CHANGING!!!",
            "TERRIBLE!!! WORST PURCHASE EVER!!! COMPLETE SCAM!!!",
            "PERFECT!!! NO FLAWS!!! INCREDIBLE!!! MUST BUY!!!",
            "HORRIBLE!!! WASTE OF MONEY!!! DON'T BUY!!!",
            "OUTSTANDING!!! CHANGED MY LIFE!!! AMAZING QUALITY!!!",
            "AWFUL!!! TOTAL GARBAGE!!! FAKE COMPANY!!!"
        ]
        
        reviews = []
        labels = []
        review_categories = []
        ratings = []
        
        for i in range(size):
            category = np.random.choice(categories)
            
            if np.random.random() > 0.5:  # Real review
                # Choose appropriate pattern for category
                patterns = real_patterns.get(category, real_patterns['default'])
                base_review = np.random.choice(patterns)
                
                # Add some variation
                if np.random.random() < noise_level:
                    base_review += " " + np.random.choice(["Really satisfied", "Good purchase", "Recommended", "Works well"])
                
                reviews.append(base_review)
                labels.append(1)
                # Real reviews tend to have more varied ratings (3-5)
                ratings.append(np.random.choice([3, 4, 4, 5, 5], p=[0.1, 0.3, 0.3, 0.2, 0.1]))
                
            else:  # Fake review
                base_review = np.random.choice(fake_patterns)
                
                # Add some variation
                if np.random.random() < noise_level:
                    base_review += " " + np.random.choice(["!!!", "AMAZING", "PERFECT", "TERRIBLE", "SCAM"])
                
                reviews.append(base_review)
                labels.append(0)
                # Fake reviews tend to be extreme (1 or 5 stars)
                ratings.append(np.random.choice([1, 5], p=[0.3, 0.7]))
            
            review_categories.append(category)
        
        df = pd.DataFrame({
            'category': review_categories,
            'rating': ratings,
            'text_': reviews,
            'label': labels
        })
        
        return df
    
    def combine_datasets(self, dataset_keys, balance=True):
        """Combine multiple datasets into one"""
        combined_data = []
        
        for key in dataset_keys:
            df = self.download_dataset(key)
            if df is not None:
                combined_data.append(df)
        
        if not combined_data:
            return None
        
        combined_df = pd.concat(combined_data, ignore_index=True)
        combined_df = combined_df.drop_duplicates(subset=['review'])
        
        if balance:
            # Balance the dataset
            min_class_size = combined_df['label'].value_counts().min()
            balanced_df = combined_df.groupby('label').sample(n=min_class_size, random_state=42)
            return balanced_df.reset_index(drop=True)
        
        return combined_df
    
    def get_dataset_stats(self, df):
        """Get comprehensive statistics for a dataset"""
        stats = {
            'total_reviews': len(df),
            'real_reviews': len(df[df['label'] == 1]),
            'fake_reviews': len(df[df['label'] == 0]),
            'balance_ratio': len(df[df['label'] == 1]) / len(df),
            'avg_review_length': df['review'].str.len().mean(),
            'min_review_length': df['review'].str.len().min(),
            'max_review_length': df['review'].str.len().max(),
            'unique_reviews': df['review'].nunique(),
            'duplicate_reviews': len(df) - df['review'].nunique()
        }
        
        return stats
    
    def export_dataset(self, df, filename, format='csv'):
        """Export dataset in various formats"""
        if format == 'csv':
            df.to_csv(filename, index=False)
        elif format == 'json':
            df.to_json(filename, orient='records', indent=2)
        elif format == 'excel':
            df.to_excel(filename, index=False)
        else:
            raise ValueError("Supported formats: csv, json, excel")
        
        print(f"Dataset exported to {filename}")

# Example usage functions
def download_all_datasets():
    """Download all available datasets"""
    downloader = DatasetDownloader()
    datasets = {}
    
    for key in downloader.datasets.keys():
        df = downloader.download_dataset(key)
        if df is not None:
            datasets[key] = df
    
    return datasets

def create_comprehensive_dataset():
    """Create a comprehensive dataset combining multiple sources"""
    downloader = DatasetDownloader()
    
    # Download and combine datasets
    dataset_keys = ["amazon_reviews", "yelp_reviews", "imdb_reviews"]
    combined_df = downloader.combine_datasets(dataset_keys, balance=True)
    
    if combined_df is not None:
        # Add synthetic data for more variety
        synthetic_df = downloader.create_synthetic_dataset(size=500)
        final_df = pd.concat([combined_df, synthetic_df], ignore_index=True)
        
        # Shuffle the dataset
        final_df = final_df.sample(frac=1, random_state=42).reset_index(drop=True)
        
        # Get statistics
        stats = downloader.get_dataset_stats(final_df)
        print("Comprehensive Dataset Statistics:")
        for key, value in stats.items():
            print(f"{key}: {value}")
        
        return final_df
    
    return None

if __name__ == "__main__":
    # Example usage
    downloader = DatasetDownloader()
    
    # List available datasets
    downloader.list_available_datasets()
    
    # Download a specific dataset
    df = downloader.download_dataset("amazon_reviews")
    if df is not None:
        print(f"Downloaded dataset with shape: {df.shape}")
        print(df.head())
    
    # Create synthetic dataset
    synthetic_df = downloader.create_synthetic_dataset(size=100)
    print(f"Synthetic dataset created with shape: {synthetic_df.shape}")
    
    # Create comprehensive dataset
    comprehensive_df = create_comprehensive_dataset()
    if comprehensive_df is not None:
        downloader.export_dataset(comprehensive_df, "comprehensive_fake_review_dataset.csv")
