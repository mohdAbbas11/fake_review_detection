# 🚀 Complete Setup Guide - Fake Review Detection System

This guide will walk you through setting up and running the Fake Review Detection System on your Windows machine.

## 📋 Prerequisites

- Python 3.7 or higher
- pip (Python package installer)
- Git (optional, for version control)

## 🔧 Installation Steps

### Step 1: Verify Python Installation
Open Command Prompt or PowerShell and run:
```bash
python --version
```
If Python is not installed, download it from [python.org](https://python.org)

### Step 2: Navigate to Project Directory
```bash
cd "C:\Users\mohdr\OneDrive\Desktop\python\fake_review_detection"
```

### Step 3: Create Virtual Environment (Recommended)
```bash
python -m venv venv
```

### Step 4: Activate Virtual Environment
```bash
# For Command Prompt
venv\Scripts\activate

# For PowerShell
venv\Scripts\Activate.ps1
```

### Step 5: Install Required Packages
```bash
pip install -r requirements.txt
```

### Step 6: Download NLTK Data
Run Python and execute:
```python
import nltk
nltk.download('punkt')
nltk.download('stopwords')
```
Or simply run the app once - it will download automatically.

## 🚀 Running the Application

### Method 1: Using the Batch File
Double-click `run_app.bat` or run in Command Prompt:
```bash
run_app.bat
```

### Method 2: Direct Command
```bash
streamlit run app.py
```

### Method 3: Using Python Module
```bash
python -m streamlit run app.py
```

## 🌐 Accessing the Application

After running the command, Streamlit will:
1. Start the local server
2. Automatically open your default browser
3. Navigate to `http://localhost:8501`

If the browser doesn't open automatically, manually visit `http://localhost:8501`

## 📊 Quick Start Guide

### 1. **Home Page**
- Overview of the system features
- Navigation instructions

### 2. **Dataset Management**
- **Sample Dataset**: Perfect for quick testing (10 sample reviews)
- **Download Datasets**: Amazon, Yelp, IMDB reviews
- **Upload Custom**: Your own CSV files with `review` and `label` columns
- **View Dataset**: Statistics and data exploration

### 3. **Model Training**
- Configure training parameters
- Train 10 different model combinations:
  - 5 algorithms: Logistic Regression, Random Forest, SVM, Naive Bayes, Gradient Boosting
  - 2 vectorizers: TF-IDF and Count Vectorizer
- View training results and best model

### 4. **Prediction**
- **Single Review**: Test individual reviews
- **Batch Prediction**: Upload CSV files for bulk processing
- Download prediction results

### 5. **Results Analysis**
- Compare model performances
- Detailed metrics and visualizations
- Export comprehensive results to Excel

## 🧪 Testing the Installation

### Quick Test
1. Run the app: `streamlit run app.py`
2. Go to "Dataset Management" → "Download Dataset"
3. Select "Sample Dataset" and click "Download Dataset"
4. Go to "Model Training" and click "Start Training"
5. Wait for training to complete (should take 1-2 minutes)
6. Go to "Prediction" and test with: "This product is amazing! Best purchase ever!"

### Advanced Test
Run the test script:
```bash
python test_datasets.py
```

## 🔍 Troubleshooting

### Common Issues

#### 1. **NLTK Data Error**
```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
```

#### 2. **Port Already in Use**
```bash
streamlit run app.py --server.port 8502
```

#### 3. **Memory Issues**
- Use smaller datasets initially
- Reduce max_features in vectorizers (edit app.py line 97)
- Close other applications to free up RAM

#### 4. **Package Installation Issues**
```bash
pip install --upgrade pip
pip install -r requirements.txt --force-reinstall
```

#### 5. **Virtual Environment Issues**
```bash
deactivate
rmdir /s venv
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Performance Tips

1. **For Large Datasets**: Increase test_size to 0.3-0.4 for faster training
2. **For Better Accuracy**: Use smaller test_size (0.1-0.2)
3. **Memory Optimization**: Reduce max_features from 5000 to 1000-2000
4. **Speed Optimization**: Remove SVM model for faster training

## 📁 File Structure

```
fake_review_detection/
├── app.py                 # Main Streamlit application
├── dataset_utils.py       # Dataset downloading utilities
├── test_datasets.py       # Testing script
├── requirements.txt       # Python dependencies
├── run_app.bat           # Launch script for Windows
├── README.md             # Project documentation
└── SETUP_GUIDE.md        # This setup guide
```

## 🎯 Usage Tips

### Dataset Format
Your CSV files should have these columns:
```csv
review,label
"Great product, highly recommended!",1
"Terrible quality, waste of money",0
```
- `review`: Text of the review
- `label`: 0 for fake, 1 for real

### Best Practices

1. **Start Small**: Use the sample dataset first
2. **Clean Data**: Remove duplicates and very short reviews
3. **Balance Dataset**: Try to have equal numbers of fake and real reviews
4. **Test Multiple Models**: Different models work better for different data
5. **Validate Results**: Always check predictions manually on a few samples

## 🆘 Getting Help

### Error Messages
- **"No dataset loaded"**: Go to Dataset Management first
- **"Please train models first"**: Complete model training before prediction
- **"File must contain 'review' column"**: Check your CSV file format

### Contact & Support
- Check the README.md for detailed documentation
- Review the code comments for technical details
- Test with the sample dataset to verify installation

## 🎉 Success Indicators

You'll know everything is working when:
- ✅ App loads without errors at `http://localhost:8501`
- ✅ Sample dataset downloads successfully
- ✅ Model training completes (typically 80-95% accuracy)
- ✅ Predictions work for single reviews
- ✅ Results analysis shows performance metrics

## 🔄 Updates and Maintenance

### Keeping Updated
```bash
pip install --upgrade streamlit
pip list --outdated
```

### Backup Your Work
- Save any custom datasets you upload
- Export model results before closing the app
- Models are not permanently saved between sessions

---

**🎊 Congratulations!** You're now ready to detect fake reviews like a pro! 

Start with the sample dataset to get familiar with the interface, then try your own data for real-world applications.

**Happy Fake Review Detection!** 🕵️‍♀️✨
