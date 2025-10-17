import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC

# Page configuration
st.set_page_config(
    page_title="Student Performance ML Analysis",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load and cache the dataset"""
    try:
        df = pd.read_csv("students_df_cleaned.csv")
        return df
    except FileNotFoundError:
        st.error("Dataset file 'students_df_cleaned.csv' not found. Please ensure it's in the same directory.")
        return None

@st.cache_data
def prepare_data(df):
    """Prepare data for modeling"""
    TARGET = "Target"
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category', 'bool']).columns.tolist()
    
    return X, y, numeric_features, categorical_features

def create_preprocessor(numeric_features, categorical_features):
    """Create preprocessing pipeline"""
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])
    
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    
    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])
    
    return preprocessor

def main():
    # Header
    st.markdown('<h1 class="main-header">🎓 Student Performance ML Analysis</h1>', unsafe_allow_html=True)
    
    # Load data
    df = load_data()
    if df is None:
        return
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.selectbox("Choose a page", [
        "📊 Data Overview", 
        "📈 Exploratory Data Analysis", 
        "🤖 Machine Learning Models",
        "🔍 Feature Analysis",
        "📋 Model Comparison"
    ])
    
    if page == "📊 Data Overview":
        data_overview_page(df)
    elif page == "📈 Exploratory Data Analysis":
        eda_page(df)
    elif page == "🤖 Machine Learning Models":
        ml_models_page(df)
    elif page == "🔍 Feature Analysis":
        feature_analysis_page(df)
    elif page == "📋 Model Comparison":
        model_comparison_page(df)

    # Initialize session state for results
    if 'model_results' not in st.session_state:
        st.session_state['model_results'] = {}

def data_overview_page(df):
    st.header("📊 Data Overview")
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Records", len(df))
    with col2:
        st.metric("Features", len(df.columns) - 1)
    with col3:
        st.metric("Target Classes", df['Target'].nunique())
    with col4:
        st.metric("Missing Values", df.isnull().sum().sum())
    
    # Dataset preview
    st.subheader("Dataset Preview")
    st.dataframe(df.head(10))
    
    # Basic statistics
    st.subheader("Statistical Summary")
    st.dataframe(df.describe())
    
    # Target distribution
    st.subheader("Target Distribution")
    col1, col2 = st.columns(2)
    
    with col1:
        fig = px.bar(x=df['Target'].value_counts().index, 
                     y=df['Target'].value_counts().values,
                     title="Target Class Distribution")
        fig.update_layout(xaxis_title="Target", yaxis_title="Count")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        fig = px.pie(values=df['Target'].value_counts().values,
                     names=df['Target'].value_counts().index,
                     title="Target Class Proportion")
        st.plotly_chart(fig, use_container_width=True)

def eda_page(df):
    st.header("📈 Exploratory Data Analysis")
    
    X, y, numeric_features, categorical_features = prepare_data(df)
    
    # Feature selection for analysis
    st.subheader("Select Features for Analysis")
    selected_numeric = st.multiselect("Numeric Features", numeric_features, default=numeric_features[:5])
    
    if selected_numeric:
        # Correlation heatmap
        st.subheader("Correlation Heatmap")
        corr_matrix = df[selected_numeric].corr()
        fig = px.imshow(corr_matrix, text_auto=True, aspect="auto",
                       title="Feature Correlation Matrix")
        st.plotly_chart(fig, use_container_width=True)
        
        # Distribution plots
        st.subheader("Feature Distributions")
        for feature in selected_numeric[:4]:  # Limit to 4 features
            col1, col2 = st.columns(2)
            
            with col1:
                fig = px.histogram(df, x=feature, color='Target', 
                                 title=f"Distribution of {feature}")
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = px.box(df, x='Target', y=feature,
                           title=f"Boxplot of {feature} by Target")
                st.plotly_chart(fig, use_container_width=True)

def feature_analysis_page(df):
    st.header("🔍 Feature Analysis")
    
    X, y, numeric_features, categorical_features = prepare_data(df)
    
    # Feature importance using Random Forest
    st.subheader("Feature Importance Analysis")
    
    if st.button("Calculate Feature Importance"):
        with st.spinner("Calculating feature importance..."):
            preprocessor = create_preprocessor(numeric_features, categorical_features)
            rf = RandomForestClassifier(n_estimators=100, random_state=42)
            
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', rf)
            ])
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            pipeline.fit(X_train, y_train)
            
            # Get feature names after preprocessing
            feature_names = numeric_features.copy()
            if categorical_features:
                cat_feature_names = pipeline.named_steps['preprocessor'].named_transformers_['cat'].named_steps['onehot'].get_feature_names_out(categorical_features)
                feature_names.extend(list(cat_feature_names))
            
            importances = pipeline.named_steps['classifier'].feature_importances_
            
            # Create feature importance dataframe
            importance_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False).head(15)
            
            # Plot feature importance
            fig = px.bar(importance_df, x='importance', y='feature',
                        orientation='h', title="Top 15 Feature Importances")
            fig.update_layout(yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig, use_container_width=True)
            
            st.dataframe(importance_df)

def ml_models_page(df):
    st.header("🤖 Machine Learning Models")
    
    X, y, numeric_features, categorical_features = prepare_data(df)
    
    # Model selection
    st.subheader("Model Configuration")
    col1, col2 = st.columns(2)
    
    with col1:
        test_size = st.slider("Test Size", 0.1, 0.5, 0.2, 0.05)
        random_state = st.number_input("Random State", value=42)
    
    with col2:
        selected_models = st.multiselect("Select Models", [
            "Logistic Regression",
            "K-Nearest Neighbors", 
            "Decision Tree",
            "Random Forest",
            "SVM"
        ], default=["Logistic Regression", "Random Forest"])
    
    if st.button("Train Models") and selected_models:
        with st.spinner("Training models..."):
            results = train_and_evaluate_models(X, y, numeric_features, categorical_features, 
                                                selected_models, test_size, random_state)
            
            # Store results in session state
            st.session_state['model_results'].update(results)
            
            # Display results
            st.subheader("Model Performance")
            
            # Metrics table from session state
            metrics_df = pd.DataFrame(results).T
            st.dataframe(metrics_df.style.highlight_max(axis=0))
            
            # Accuracy comparison
            fig = px.bar(x=list(results.keys()), 
                        y=[results[model]['Accuracy'] for model in results.keys()],
                        title="Model Accuracy Comparison")
            fig.update_layout(xaxis_title="Models", yaxis_title="Accuracy")
            st.plotly_chart(fig, use_container_width=True)

def model_comparison_page(df):
    st.header("📋 Model Comparison")
    
    X, y, numeric_features, categorical_features = prepare_data(df)
    
    st.info("This page compares models trained on the 'Machine Learning Models' page or by running a new analysis here.")

    # Use a button to trigger a full analysis
    if st.button("Run New Comprehensive Analysis (All Models)"):
        with st.spinner("Training all models..."):
            all_models = ["Logistic Regression", "K-Nearest Neighbors", "Decision Tree", "Random Forest", "SVM"]
            results = train_and_evaluate_models(X, y, numeric_features, categorical_features, all_models, 0.2, 42)
            st.session_state['model_results'].update(results)
            st.success("Comprehensive analysis complete!")

    # Display results if available in session state
    if not st.session_state['model_results']:
        st.warning("No models have been trained yet. Please train models on the 'Machine Learning Models' page or run a new analysis above.")
        return

    results = st.session_state['model_results']
    st.subheader("Model Comparison Results")

    # Create comparison visualizations
    col1, col2 = st.columns(2)
    
    with col1:
        # Accuracy comparison
        fig = px.bar(x=list(results.keys()), 
                   y=[results[model]['Accuracy'] for model in results.keys()],
                   title="Accuracy Comparison")
        st.plotly_chart(fig, use_container_width=True)
    
    with col2:
        # Precision comparison
        fig = px.bar(x=list(results.keys()), 
                   y=[results[model]['Precision'] for model in results.keys()],
                   title="Precision Comparison")
        st.plotly_chart(fig, use_container_width=True)
    
    # Detailed metrics table
    st.subheader("Detailed Performance Metrics")
    metrics_df = pd.DataFrame(results).T
    st.dataframe(metrics_df.style.highlight_max(axis=0))
    
    # Best model recommendation
    best_model = max(results.keys(), key=lambda x: results[x]['Accuracy'])
    st.success(f"🏆 Best performing model: **{best_model}** with accuracy: {results[best_model]['Accuracy']:.4f}")

def train_and_evaluate_models(X, y, numeric_features, categorical_features, selected_models, test_size, random_state):
    """Train and evaluate selected models"""
    
    # Preprocessing
    preprocessor = create_preprocessor(numeric_features, categorical_features)
    
    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # Models dictionary
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "K-Nearest Neighbors": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(random_state=random_state),
        "SVM": SVC()
    }
    
    results = {}
    
    for model_name in selected_models:
        if model_name in models:
            # Create pipeline
            pipeline = Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', models[model_name])
            ])
            
            # Train model
            pipeline.fit(X_train, y_train)
            
            # Make predictions
            y_pred = pipeline.predict(X_test)
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
            
            results[model_name] = {
                'Accuracy': accuracy,
                'Precision': report['weighted avg']['precision'],
                'Recall': report['weighted avg']['recall'],
                'F1-Score': report['weighted avg']['f1-score']
            }
    
    return results

if __name__ == "__main__":
    main()