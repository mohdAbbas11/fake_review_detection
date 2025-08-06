# Fake Review Detection System 🔍

A comprehensive Streamlit application for detecting fake reviews using multiple machine learning models with automatic dataset downloading capabilities.

## Features

- 📊 **Dataset Management**: Download predefined datasets (Amazon, Yelp, IMDB) or upload custom datasets
- 🤖 **Enhanced Model Training**: Train multiple ML models with rich features including:
  - **Algorithms**: Logistic Regression, Random Forest, SVM, Naive Bayes, Gradient Boosting
  - **Text Features**: TF-IDF and Count Vectorization with n-grams
  - **Additional Features**: Product category and rating analysis
  - **Combined Features**: ~5000+ features per model
- 🔮 **Prediction**: Single review prediction and batch prediction capabilities
- 📈 **Results Analysis**: Comprehensive model performance analysis and comparison
- 💾 **Export**: Download results and model performance metrics

## Installation

1. **Clone or download the project files to your local machine**

2. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the Streamlit app:**
   ```bash
   streamlit run app.py
   ```

## Usage Guide

### 1. Dataset Management
- **Download Datasets**: Choose from predefined datasets (Amazon, Yelp, IMDB) or use the sample dataset
- **Upload Custom Dataset**: Upload your own CSV file with 'review' and 'label' columns
- **View Dataset**: Explore dataset statistics, distribution, and sample data

### 2. Model Training
- Load a dataset first
- Configure training parameters (test size, random state)
- Click "Start Training" to train all models with different vectorizers
- View training results and identify the best performing model

### 3. Prediction
- **Single Review**: Enter a review text and get instant prediction
- **Batch Prediction**: Upload a CSV file with reviews for bulk prediction
- Choose from trained models for predictions
- Download prediction results

### 4. Results Analysis
- Compare all trained models' performance
- View detailed metrics (precision, recall, F1-score)
- Export comprehensive results to Excel format

## Dataset Format

For custom datasets, ensure your CSV file has the following columns:
- `text_`: Text of the review (required)
- `label`: Binary label (0 for fake, 1 for real) (required)
- `category`: Product/service category (optional)
- `rating`: Numerical rating 1-5 (optional)

Example:
```csv
category,rating,text_,label
Electronics,5,"Great smartphone with excellent battery life!",1
Electronics,5,"BEST PHONE EVER!!! 5 STARS!!! AMAZING!!!",0
Beauty,4,"Love this lipstick, great color and long-lasting.",1
Beauty,1,"TERRIBLE PRODUCT!!! COMPLETE SCAM!!!",0
```

## Models Used

The application trains and compares the following models:

1. **Logistic Regression**: Linear classifier good for baseline performance
2. **Random Forest**: Ensemble method robust to overfitting
3. **Support Vector Machine (SVM)**: Effective for high-dimensional text data
4. **Naive Bayes**: Classical text classification algorithm
5. **Gradient Boosting**: Advanced ensemble method for better accuracy

Each model is trained with two different vectorizers:
- **TF-IDF Vectorizer**: Term frequency-inverse document frequency
- **Count Vectorizer**: Simple word count based features

## Enhanced Feature Engineering

The application uses sophisticated feature engineering:

### Text Processing:
- Converts to lowercase
- Removes special characters and digits
- Removes stopwords
- Applies stemming
- TF-IDF and Count vectorization with n-grams (1-2 grams)

### Additional Features:
- **Category Encoding**: Product/service category as numerical features
- **Rating Analysis**: Normalized rating scores (0-1 scale)
- **Feature Combination**: Sparse matrix combination of text + metadata
- **Smart Defaults**: Missing categories/ratings filled intelligently

## Performance Metrics

The app provides comprehensive evaluation metrics:
- **Accuracy**: Overall correctness
- **Precision**: True positive rate for each class
- **Recall**: Sensitivity for each class
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of predictions

## Technical Details

- **Framework**: Streamlit for web interface
- **ML Library**: scikit-learn for machine learning models
- **Text Processing**: NLTK for natural language processing
- **Visualization**: Plotly for interactive charts
- **Data Handling**: Pandas for data manipulation

## File Structure

```
fake_review_detection/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Sample Datasets

The app includes access to several predefined datasets:

1. **Amazon Product Reviews**: Labeled Amazon product reviews
2. **Yelp Reviews**: Restaurant and business reviews from Yelp
3. **IMDB Reviews**: Movie reviews dataset
4. **Sample Dataset**: Small demo dataset for testing

## Troubleshooting

### Common Issues:

1. **NLTK Data Error**: The app automatically downloads required NLTK data, but if you encounter issues:
   ```python
   import nltk
   nltk.download('punkt')
   nltk.download('stopwords')
   ```

2. **Memory Issues**: For large datasets, consider using a smaller test size or reducing max_features in vectorizers.

3. **Installation Issues**: Ensure you have Python 3.7+ and all dependencies installed correctly.

## Future Enhancements

- Deep learning models (LSTM, BERT)
- Real-time model updating
- Advanced text preprocessing options
- Model deployment capabilities
- API endpoints for integration

## License

This project is open source and available under the MIT License.

## Contributing

Feel free to fork this project and submit pull requests for any improvements.

---

**Happy Fake Review Detection!** 🕵️‍♀️
