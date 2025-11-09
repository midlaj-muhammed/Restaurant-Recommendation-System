"""
Content-Based Filtering Recommendation Engine
Implements similarity calculation and restaurant recommendations
"""

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler


class RestaurantRecommendationEngine:
    """
    Content-based filtering recommendation engine for restaurants
    """
    
    def __init__(self, df, cuisine_vectors, vectorizer, scalers):
        """
        Initialize the recommendation engine
        
        Args:
            df: Preprocessed DataFrame with restaurant data
            cuisine_vectors: TF-IDF vectors for cuisines
            vectorizer: TF-IDF vectorizer
            scalers: Dictionary of scalers for normalization
        """
        self.df = df
        self.cuisine_vectors = cuisine_vectors
        self.vectorizer = vectorizer
        self.scalers = scalers
        
    def create_user_preference_vector(self, user_preferences):
        """
        Create a feature vector representing user preferences
        
        Args:
            user_preferences: Dictionary containing:
                - cuisines: List of preferred cuisine types
                - price_range: Preferred price range (1-4)
                - has_table_booking: Boolean
                - has_online_delivery: Boolean
                - min_rating: Minimum rating threshold (0-5)
                
        Returns:
            Dictionary with preference vectors for different features
        """
        # Create cuisine preference string
        cuisine_str = ', '.join(user_preferences.get('cuisines', []))
        if not cuisine_str:
            cuisine_str = ''
        
        # Transform cuisine preferences to TF-IDF vector
        cuisine_pref_vector = self.vectorizer.transform([cuisine_str.lower()])
        
        # Normalize price range preference
        price_range = user_preferences.get('price_range', 2)
        price_range_normalized = self.scalers['price_range'].transform(
            np.array([[price_range]])
        )[0][0]
        
        # Binary features
        has_table_booking = 1 if user_preferences.get('has_table_booking', False) else 0
        has_online_delivery = 1 if user_preferences.get('has_online_delivery', False) else 0
        
        # Min rating (already normalized in preprocessing)
        min_rating = user_preferences.get('min_rating', 0)
        min_rating_normalized = self.scalers['rating'].transform(
            np.array([[min_rating]])
        )[0][0]
        
        return {
            'cuisine': cuisine_pref_vector,
            'price_range': price_range_normalized,
            'has_table_booking': has_table_booking,
            'has_online_delivery': has_online_delivery,
            'min_rating': min_rating_normalized
        }
    
    def calculate_similarity(self, user_pref_vector, weights=None):
        """
        Calculate similarity scores between user preferences and restaurants
        
        Args:
            user_pref_vector: User preference vector dictionary
            weights: Dictionary of weights for different features
                    Default: {'cuisine': 0.4, 'price': 0.2, 'features': 0.2, 'rating': 0.2}
                    
        Returns:
            Array of similarity scores for each restaurant
        """
        if weights is None:
            weights = {
                'cuisine': 0.4,
                'price': 0.2,
                'features': 0.2,
                'rating': 0.2
            }
        
        n_restaurants = len(self.df)
        similarity_scores = np.zeros(n_restaurants)
        
        # Cuisine similarity (cosine similarity)
        cuisine_similarities = cosine_similarity(
            user_pref_vector['cuisine'],
            self.cuisine_vectors
        )[0]
        similarity_scores += weights['cuisine'] * cuisine_similarities
        
        # Price range similarity (inverse distance)
        price_diff = np.abs(
            self.df['Price range_normalized'].values - user_pref_vector['price_range']
        )
        price_similarity = 1 - price_diff  # Closer prices = higher similarity
        price_similarity = np.clip(price_similarity, 0, 1)
        similarity_scores += weights['price'] * price_similarity
        
        # Feature similarity (binary matching)
        feature_similarity = np.zeros(n_restaurants)
        if user_pref_vector['has_table_booking']:
            feature_similarity += 0.5 * self.df['Has Table booking'].values
        if user_pref_vector['has_online_delivery']:
            feature_similarity += 0.5 * self.df['Has Online delivery'].values
        similarity_scores += weights['features'] * feature_similarity
        
        # Rating similarity (prefer higher ratings)
        # Filter by minimum rating first
        rating_mask = self.df['Aggregate rating_normalized'].values >= user_pref_vector['min_rating']
        rating_similarity = self.df['Aggregate rating_normalized'].values * rating_mask
        similarity_scores += weights['rating'] * rating_similarity
        
        return similarity_scores
    
    def recommend(self, user_preferences, top_n=10, weights=None):
        """
        Get top N restaurant recommendations based on user preferences
        
        Args:
            user_preferences: Dictionary of user preferences
            top_n: Number of recommendations to return
            weights: Feature weights for similarity calculation
            
        Returns:
            DataFrame with top N recommendations and similarity scores
        """
        # Create user preference vector
        user_pref_vector = self.create_user_preference_vector(user_preferences)
        
        # Calculate similarity scores
        similarity_scores = self.calculate_similarity(user_pref_vector, weights)
        
        # Create results DataFrame
        results_df = self.df.copy()
        results_df['Similarity Score'] = similarity_scores
        
        # Sort by similarity score (descending)
        results_df = results_df.sort_values('Similarity Score', ascending=False)
        
        # Select top N
        top_recommendations = results_df.head(top_n).copy()
        
        # Select relevant columns for output
        output_columns = [
            'Restaurant Name',
            'City',
            'Cuisines',
            'Price range',
            'Average Cost for two',
            'Currency',
            'Aggregate rating',
            'Votes',
            'Has Table booking',
            'Has Online delivery',
            'Similarity Score'
        ]
        
        return top_recommendations[output_columns]
    
    def get_available_cuisines(self):
        """
        Get list of all available cuisine types in the dataset
        
        Returns:
            Set of unique cuisine types
        """
        all_cuisines = set()
        for cuisines in self.df['Cuisines'].dropna():
            cuisine_list = [c.strip() for c in str(cuisines).split(',')]
            all_cuisines.update(cuisine_list)
        return sorted(all_cuisines)

