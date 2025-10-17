# Student Performance ML Analysis - Streamlit App

This Streamlit application provides an interactive interface for analyzing student performance data using machine learning techniques.

## Features

### 📊 Data Overview
- Dataset statistics and preview
- Target distribution visualization
- Missing values analysis

### 📈 Exploratory Data Analysis
- Interactive correlation heatmaps
- Feature distribution plots
- Boxplots by target class

### 🤖 Machine Learning Models
- Multiple algorithm support:
  - Logistic Regression
  - K-Nearest Neighbors
  - Decision Tree
  - Random Forest
  - Support Vector Machine
- Configurable train/test split
- Real-time model training

### 🔍 Feature Analysis
- Feature importance calculation
- Interactive feature selection
- Top contributing features visualization

### 📋 Model Comparison
- Comprehensive performance metrics
- Side-by-side model comparison
- Best model recommendation

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

2. Run the Streamlit app:
```bash
streamlit run streamlit_app.py
```

## File Structure
```
├── streamlit_app.py          # Main Streamlit application
├── students_df_cleaned.csv   # Dataset file
├── requirements.txt          # Python dependencies
└── README.md                # This file
```

## Usage

1. Launch the app using the command above
2. Navigate through different pages using the sidebar
3. Interact with visualizations and model parameters
4. Compare model performances and analyze results

## Dataset

The app uses the `students_df_cleaned.csv` file which should contain student performance data with various features and a 'Target' column for classification.

## Additional Features

- **Interactive Visualizations**: Built with Plotly for better user experience
- **Caching**: Data loading and processing are cached for better performance
- **Responsive Design**: Works well on different screen sizes
- **Real-time Analysis**: Models are trained on-demand based on user selections
- **Export Ready**: Results can be easily exported or shared

## Requirements

- Python 3.7+
- All packages listed in requirements.txt
- Dataset file in the same directory as the app

## Troubleshooting

If you encounter any issues:
1. Ensure all dependencies are installed correctly
2. Check that the dataset file is in the correct location
3. Verify Python version compatibility
4. Clear Streamlit cache if needed: `streamlit cache clear`