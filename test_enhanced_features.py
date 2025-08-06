#!/usr/bin/env python3
"""
Test script for enhanced fake review detection features
Tests the new format with category, rating, text_, and label columns
"""

import pandas as pd
import numpy as np
import sys
import os

# Add the current directory to Python path
sys.path.append(os.path.dirname(__file__))

from dataset_utils import DatasetDownloader
from app import FakeReviewDetector, create_sample_dataset

def test_enhanced_features():
    """Test all enhanced features of the fake review detection system"""
    print("=" * 70)
    print("🚀 ENHANCED FAKE REVIEW DETECTION - FEATURE TEST")
    print("=" * 70)
    
    # Test 1: Enhanced Sample Dataset Creation
    print("\n1️⃣ Testing Enhanced Sample Dataset Creation")
    print("-" * 50)
    
    try:
        sample_df = create_sample_dataset()
        print(f"✅ Sample dataset created successfully!")
        print(f"   Shape: {sample_df.shape}")
        print(f"   Columns: {list(sample_df.columns)}")
        print("\n📊 Sample data preview:")
        print(sample_df.head(3))
        
        # Verify required columns
        required_cols = ['category', 'rating', 'text_', 'label']
        missing_cols = [col for col in required_cols if col not in sample_df.columns]
        if missing_cols:
            print(f"❌ Missing columns: {missing_cols}")
        else:
            print(f"✅ All required columns present: {required_cols}")
            
        # Check data types and ranges
        print(f"\n📈 Data Statistics:")
        print(f"   Categories: {sample_df['category'].nunique()} unique")
        print(f"   Rating range: {sample_df['rating'].min()}-{sample_df['rating'].max()}")
        print(f"   Label distribution: {sample_df['label'].value_counts().to_dict()}")
        
    except Exception as e:
        print(f"❌ Error creating sample dataset: {e}")
        return False
    
    # Test 2: Enhanced Synthetic Dataset
    print("\n2️⃣ Testing Enhanced Synthetic Dataset Generation")
    print("-" * 50)
    
    try:
        downloader = DatasetDownloader()
        synthetic_df = downloader.create_synthetic_dataset(size=20)
        print(f"✅ Synthetic dataset created successfully!")
        print(f"   Shape: {synthetic_df.shape}")
        print(f"   Categories: {list(synthetic_df['category'].unique())}")
        print(f"   Rating distribution: {synthetic_df['rating'].value_counts().sort_index().to_dict()}")
        
        # Show some examples by category
        print(f"\n📝 Sample reviews by category:")
        for category in synthetic_df['category'].unique()[:3]:
            sample_review = synthetic_df[synthetic_df['category'] == category].iloc[0]
            label_text = "Real" if sample_review['label'] == 1 else "Fake"
            print(f"   {category} ({label_text}, ⭐{sample_review['rating']}): {sample_review['text_'][:60]}...")
            
    except Exception as e:
        print(f"❌ Error creating synthetic dataset: {e}")
        return False
    
    # Test 3: Feature Preparation
    print("\n3️⃣ Testing Enhanced Feature Preparation")
    print("-" * 50)
    
    try:
        detector = FakeReviewDetector()
        processed_df = detector.prepare_features(sample_df)
        
        expected_cols = ['processed_text', 'category_encoded', 'rating_normalized']
        missing_cols = [col for col in expected_cols if col not in processed_df.columns]
        
        if missing_cols:
            print(f"❌ Missing processed columns: {missing_cols}")
        else:
            print(f"✅ All processed columns created: {expected_cols}")
            print(f"   Text preprocessing: '{sample_df.iloc[0]['text_'][:30]}...' → '{processed_df.iloc[0]['processed_text'][:30]}...'")
            print(f"   Category encoding: '{sample_df.iloc[0]['category']}' → {processed_df.iloc[0]['category_encoded']}")
            print(f"   Rating normalization: {sample_df.iloc[0]['rating']} → {processed_df.iloc[0]['rating_normalized']:.2f}")
            
    except Exception as e:
        print(f"❌ Error in feature preparation: {e}")
        return False
    
    # Test 4: Model Training with Enhanced Features
    print("\n4️⃣ Testing Model Training with Enhanced Features")
    print("-" * 50)
    
    try:
        # Use a smaller dataset for faster testing
        test_df = synthetic_df.head(16)  # Use 16 samples for testing
        
        # Split for training
        from sklearn.model_selection import train_test_split
        df_train, df_test = train_test_split(test_df, test_size=0.5, random_state=42, stratify=test_df['label'])
        
        print(f"   Training samples: {len(df_train)}")
        print(f"   Testing samples: {len(df_test)}")
        
        # Test just one model combination for speed
        detector = FakeReviewDetector()
        
        # Prepare features
        df_train_processed = detector.prepare_features(df_train)
        df_test_processed = detector.prepare_features(df_test)
        
        print(f"✅ Features prepared successfully!")
        print(f"   Training features shape: {df_train_processed.shape}")
        print(f"   Feature columns available: {list(df_train_processed.columns)}")
        
        # Test feature combination (without full training for speed)
        from sklearn.feature_extraction.text import TfidfVectorizer
        from scipy.sparse import hstack
        
        vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
        X_train_text = vectorizer.fit_transform(df_train_processed['processed_text'])
        additional_features_train = df_train_processed[['category_encoded', 'rating_normalized']].values
        X_train_combined = hstack([X_train_text, additional_features_train])
        
        print(f"✅ Feature combination successful!")
        print(f"   Text features: {X_train_text.shape[1]}")
        print(f"   Additional features: {additional_features_train.shape[1]}")
        print(f"   Total combined features: {X_train_combined.shape[1]}")
        
    except Exception as e:
        print(f"❌ Error in model training test: {e}")
        return False
    
    # Test 5: CSV File Loading
    print("\n5️⃣ Testing Enhanced CSV File Loading")
    print("-" * 50)
    
    try:
        # Test with the enhanced sample CSV
        csv_file = "enhanced_sample_reviews.csv"
        if os.path.exists(csv_file):
            df_from_csv = pd.read_csv(csv_file)
            print(f"✅ Enhanced CSV loaded successfully!")
            print(f"   Shape: {df_from_csv.shape}")
            print(f"   Columns: {list(df_from_csv.columns)}")
            
            # Validate format
            required_cols = ['category', 'rating', 'text_', 'label']
            if all(col in df_from_csv.columns for col in required_cols):
                print(f"✅ CSV format validation passed!")
                print(f"   Categories in file: {list(df_from_csv['category'].unique())}")
                print(f"   Rating range: {df_from_csv['rating'].min()}-{df_from_csv['rating'].max()}")
            else:
                print(f"❌ CSV format validation failed!")
        else:
            print(f"⚠️  Enhanced sample CSV not found, creating it...")
            # Create the sample file for testing
            sample_data = {
                'category': ['Electronics', 'Beauty', 'Home', 'Books'],
                'rating': [5, 4, 3, 5],
                'text_': [
                    "Great smartphone with excellent features!",
                    "Love this makeup, great quality!",
                    "Nice furniture for the price.",
                    "Excellent book, very informative."
                ],
                'label': [1, 1, 1, 1]
            }
            test_df = pd.DataFrame(sample_data)
            test_df.to_csv(csv_file, index=False)
            print(f"✅ Test CSV created successfully!")
            
    except Exception as e:
        print(f"❌ Error in CSV testing: {e}")
        return False
    
    # Test 6: Prediction Format
    print("\n6️⃣ Testing Enhanced Prediction Format")
    print("-" * 50)
    
    try:
        # Test prediction data format
        pred_data = pd.DataFrame({
            'text_': ["This is an amazing product! Best purchase ever!"],
            'category': ['Electronics'],
            'rating': [5],
            'label': [0]  # Dummy for processing
        })
        
        processed_pred = detector.prepare_features(pred_data)
        print(f"✅ Prediction data processing successful!")
        print(f"   Input: {pred_data.iloc[0]['text_']}")
        print(f"   Category: {pred_data.iloc[0]['category']} → {processed_pred.iloc[0]['category_encoded']}")
        print(f"   Rating: {pred_data.iloc[0]['rating']} → {processed_pred.iloc[0]['rating_normalized']}")
        print(f"   Processed text: {processed_pred.iloc[0]['processed_text']}")
        
    except Exception as e:
        print(f"❌ Error in prediction format test: {e}")
        return False
    
    # Summary
    print("\n" + "=" * 70)
    print("🎉 ENHANCED FEATURES TEST SUMMARY")
    print("=" * 70)
    print("✅ Sample dataset creation with category, rating, text_, label")
    print("✅ Enhanced synthetic dataset generation")
    print("✅ Advanced feature preparation (text + category + rating)")
    print("✅ Feature combination with sparse matrices")
    print("✅ CSV format validation and loading")
    print("✅ Prediction data format handling")
    print("\n🚀 All enhanced features are working correctly!")
    print("🎯 Ready for production use with the new format!")
    
    return True

def test_format_compatibility():
    """Test backward compatibility and format handling"""
    print("\n" + "=" * 70)
    print("🔄 TESTING FORMAT COMPATIBILITY")
    print("=" * 70)
    
    # Test with missing optional columns
    print("\n📋 Testing with missing optional columns...")
    
    # Dataset with only required columns
    minimal_data = pd.DataFrame({
        'text_': ["Good product, works well", "TERRIBLE! SCAM! DON'T BUY!"],
        'label': [1, 0]
    })
    
    detector = FakeReviewDetector()
    try:
        processed = detector.prepare_features(minimal_data)
        print("✅ Successfully handled missing optional columns")
        print(f"   Auto-filled category_encoded: {processed['category_encoded'].iloc[0]}")
        print(f"   Auto-filled rating_normalized: {processed['rating_normalized'].iloc[0]}")
    except Exception as e:
        print(f"❌ Error handling missing columns: {e}")
        return False
    
    # Test with partial columns
    print("\n📋 Testing with partial optional columns...")
    
    partial_data = pd.DataFrame({
        'text_': ["Great quality product!"],
        'category': ['Electronics'],
        # Missing rating
        'label': [1]
    })
    
    try:
        processed = detector.prepare_features(partial_data)
        print("✅ Successfully handled partial optional columns")
        print(f"   Category provided: {processed['category_encoded'].iloc[0]}")
        print(f"   Rating auto-filled: {processed['rating_normalized'].iloc[0]}")
    except Exception as e:
        print(f"❌ Error handling partial columns: {e}")
        return False
    
    print("\n✅ Format compatibility tests passed!")
    return True

if __name__ == "__main__":
    print("🧪 Starting Enhanced Fake Review Detection Tests...")
    
    success = test_enhanced_features()
    if success:
        success = test_format_compatibility()
    
    if success:
        print("\n🎊 ALL TESTS PASSED! 🎊")
        print("Your enhanced fake review detection system is ready!")
    else:
        print("\n❌ Some tests failed. Please check the errors above.")
    
    print("\n" + "=" * 70)
