#!/usr/bin/env python3
"""
Test script for the fake review detection dataset functionality
"""

import sys
import os
sys.path.append(os.path.dirname(__file__))

from dataset_utils import DatasetDownloader
import pandas as pd

def test_dataset_downloading():
    """Test dataset downloading functionality"""
    print("=" * 60)
    print("FAKE REVIEW DETECTION - DATASET TEST")
    print("=" * 60)
    
    # Initialize downloader
    downloader = DatasetDownloader()
    
    # List available datasets
    print("\n1. Available Datasets:")
    print("-" * 30)
    downloader.list_available_datasets()
    
    # Test sample dataset creation
    print("\n2. Creating Sample Dataset:")
    print("-" * 30)
    sample_df = downloader.create_synthetic_dataset(size=50)
    print(f"Sample dataset shape: {sample_df.shape}")
    print("\nFirst 5 rows:")
    print(sample_df.head())
    
    # Get dataset statistics
    print("\n3. Dataset Statistics:")
    print("-" * 30)
    stats = downloader.get_dataset_stats(sample_df)
    for key, value in stats.items():
        print(f"{key}: {value}")
    
    # Test downloading a real dataset
    print("\n4. Downloading Amazon Reviews Dataset:")
    print("-" * 30)
    try:
        amazon_df = downloader.download_dataset("amazon_reviews")
        if amazon_df is not None:
            print(f"Amazon dataset downloaded successfully!")
            print(f"Shape: {amazon_df.shape}")
            print("\nFirst 3 reviews:")
            for i in range(min(3, len(amazon_df))):
                review = amazon_df.iloc[i]['review'][:100] + "..." if len(amazon_df.iloc[i]['review']) > 100 else amazon_df.iloc[i]['review']
                label = "Real" if amazon_df.iloc[i]['label'] == 1 else "Fake"
                print(f"{i+1}. [{label}] {review}")
        else:
            print("Failed to download Amazon dataset")
    except Exception as e:
        print(f"Error downloading Amazon dataset: {e}")
    
    # Export sample dataset
    print("\n5. Exporting Sample Dataset:")
    print("-" * 30)
    try:
        downloader.export_dataset(sample_df, "sample_fake_reviews.csv")
        print("Sample dataset exported successfully!")
        
        # Verify the export
        if os.path.exists("sample_fake_reviews.csv"):
            exported_df = pd.read_csv("sample_fake_reviews.csv")
            print(f"Exported file verified - Shape: {exported_df.shape}")
    except Exception as e:
        print(f"Error exporting dataset: {e}")
    
    print("\n" + "=" * 60)
    print("DATASET TEST COMPLETED")
    print("=" * 60)

if __name__ == "__main__":
    test_dataset_downloading()
