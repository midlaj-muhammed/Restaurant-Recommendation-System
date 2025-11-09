"""
Data Preprocessing Module for Restaurant Recommendation System
Handles missing values, encoding categorical variables, and feature engineering
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler


def load_data(file_path):
    """
    Load the restaurant dataset from CSV file
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame with restaurant data
    """
    df = pd.read_csv(file_path)
    return df


def handle_missing_values(df):
    """
    Handle missing values in the dataset
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values handled
    """
    df = df.copy()
    
    # Fill missing cuisines with "Unknown"
    df['Cuisines'] = df['Cuisines'].fillna('Unknown')
    
    # Handle missing ratings - set to 0 if missing
    df['Aggregate rating'] = df['Aggregate rating'].fillna(0)
    
    # Handle missing votes - set to 0 if missing
    df['Votes'] = df['Votes'].fillna(0)
    
    # Handle missing price range - set to median (2) if missing
    df['Price range'] = df['Price range'].fillna(df['Price range'].median())
    
    # Handle missing average cost - set to median if missing
    median_cost = df['Average Cost for two'].median()
    df['Average Cost for two'] = df['Average Cost for two'].fillna(median_cost)
    
    # Handle missing binary features - default to "No"
    df['Has Table booking'] = df['Has Table booking'].fillna('No')
    df['Has Online delivery'] = df['Has Online delivery'].fillna('No')
    
    return df


def encode_categorical_variables(df):
    """
    Encode categorical variables to numerical format
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with encoded categorical variables
    """
    df = df.copy()
    
    # Encode binary features (Yes/No to 1/0)
    df['Has Table booking'] = df['Has Table booking'].map({'Yes': 1, 'No': 0})
    df['Has Online delivery'] = df['Has Online delivery'].map({'Yes': 1, 'No': 0})
    
    # Ensure price range is integer (1-4)
    df['Price range'] = df['Price range'].astype(int)
    
    return df


def normalize_features(df):
    """
    Normalize numerical features to [0, 1] range
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with normalized features and scalers for inverse transform
    """
    df = df.copy()
    
    # Initialize scalers
    cost_scaler = MinMaxScaler()
    rating_scaler = MinMaxScaler()
    price_range_scaler = MinMaxScaler()
    
    # Normalize average cost for two
    df['Average Cost for two_normalized'] = cost_scaler.fit_transform(
        df[['Average Cost for two']].values
    ).flatten()
    
    # Normalize aggregate rating
    df['Aggregate rating_normalized'] = rating_scaler.fit_transform(
        df[['Aggregate rating']].values
    ).flatten()
    
    # Normalize price range (1-4 scale)
    df['Price range_normalized'] = price_range_scaler.fit_transform(
        df[['Price range']].values
    ).flatten()
    
    scalers = {
        'cost': cost_scaler,
        'rating': rating_scaler,
        'price_range': price_range_scaler
    }
    
    return df, scalers


def create_cuisine_vectors(df):
    """
    Create TF-IDF vectors for cuisine types
    
    Args:
        df: Input DataFrame with Cuisines column
        
    Returns:
        TF-IDF matrix and vectorizer
    """
    # Clean and prepare cuisine strings
    cuisines = df['Cuisines'].astype(str).str.lower()
    
    # Create TF-IDF vectorizer
    vectorizer = TfidfVectorizer(
        max_features=1000,
        ngram_range=(1, 2),
        stop_words='english'
    )
    
    # Fit and transform
    cuisine_vectors = vectorizer.fit_transform(cuisines)
    
    return cuisine_vectors, vectorizer


def preprocess_data(file_path):
    """
    Main preprocessing function that combines all preprocessing steps
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        Dictionary containing:
            - df: Preprocessed DataFrame
            - cuisine_vectors: TF-IDF vectors for cuisines
            - vectorizer: TF-IDF vectorizer
            - scalers: Dictionary of scalers for normalization
    """
    # Load data
    df = load_data(file_path)
    
    # Handle missing values
    df = handle_missing_values(df)
    
    # Encode categorical variables
    df = encode_categorical_variables(df)
    
    # Normalize features
    df, scalers = normalize_features(df)
    
    # Create cuisine vectors
    cuisine_vectors, vectorizer = create_cuisine_vectors(df)
    
    return {
        'df': df,
        'cuisine_vectors': cuisine_vectors,
        'vectorizer': vectorizer,
        'scalers': scalers
    }


if __name__ == '__main__':
    # Test the preprocessing
    file_path = 'Dataset .csv'
    result = preprocess_data(file_path)
    
    print("Preprocessing completed successfully!")
    print(f"Dataset shape: {result['df'].shape}")
    print(f"Cuisine vectors shape: {result['cuisine_vectors'].shape}")
    print(f"\nSample data:")
    print(result['df'][['Restaurant Name', 'Cuisines', 'Price range', 
                        'Average Cost for two', 'Aggregate rating', 
                        'Has Table booking', 'Has Online delivery']].head())

