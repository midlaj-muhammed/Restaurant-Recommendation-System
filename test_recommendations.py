"""
Testing Script for Restaurant Recommendation System
Tests various scenarios and evaluates recommendation quality
"""

from preprocess_data import preprocess_data
from recommendation_engine import RestaurantRecommendationEngine


def test_single_cuisine_preference(engine):
    """
    Test recommendation with single cuisine preference
    
    Args:
        engine: RestaurantRecommendationEngine instance
    """
    print("\n" + "="*80)
    print("TEST 1: Single Cuisine Preference (Japanese)")
    print("="*80)
    
    user_prefs = {
        'cuisines': ['Japanese'],
        'price_range': 3,
        'has_table_booking': False,
        'has_online_delivery': False,
        'min_rating': 4.0
    }
    
    recommendations = engine.recommend(user_prefs, top_n=5)
    
    print(f"\nFound {len(recommendations)} recommendations:")
    for idx, (_, restaurant) in enumerate(recommendations.iterrows(), 1):
        print(f"{idx}. {restaurant['Restaurant Name']} - "
              f"{restaurant['Cuisines']} - "
              f"Rating: {restaurant['Aggregate rating']:.2f} - "
              f"Similarity: {restaurant['Similarity Score']:.4f}")
    
    # Verify recommendations contain Japanese cuisine
    japanese_count = sum(1 for _, r in recommendations.iterrows() 
                         if 'Japanese' in str(r['Cuisines']))
    print(f"\nVerification: {japanese_count}/{len(recommendations)} recommendations contain 'Japanese' cuisine")
    
    return recommendations


def test_multiple_cuisine_preference(engine):
    """
    Test recommendation with multiple cuisine preferences
    
    Args:
        engine: RestaurantRecommendationEngine instance
    """
    print("\n" + "="*80)
    print("TEST 2: Multiple Cuisine Preferences (Italian, Pizza)")
    print("="*80)
    
    user_prefs = {
        'cuisines': ['Italian', 'Pizza'],
        'price_range': 2,
        'has_table_booking': False,
        'has_online_delivery': False,
        'min_rating': 3.5
    }
    
    recommendations = engine.recommend(user_prefs, top_n=5)
    
    print(f"\nFound {len(recommendations)} recommendations:")
    for idx, (_, restaurant) in enumerate(recommendations.iterrows(), 1):
        print(f"{idx}. {restaurant['Restaurant Name']} - "
              f"{restaurant['Cuisines']} - "
              f"Rating: {restaurant['Aggregate rating']:.2f} - "
              f"Similarity: {restaurant['Similarity Score']:.4f}")
    
    # Verify recommendations contain at least one preferred cuisine
    matching_count = sum(1 for _, r in recommendations.iterrows() 
                        if any(cuisine in str(r['Cuisines']) 
                              for cuisine in ['Italian', 'Pizza']))
    print(f"\nVerification: {matching_count}/{len(recommendations)} recommendations match preferred cuisines")
    
    return recommendations


def test_price_range_filtering(engine):
    """
    Test recommendation with specific price range
    
    Args:
        engine: RestaurantRecommendationEngine instance
    """
    print("\n" + "="*80)
    print("TEST 3: Price Range Filtering (Budget - Price Range 1)")
    print("="*80)
    
    user_prefs = {
        'cuisines': [],
        'price_range': 1,
        'has_table_booking': False,
        'has_online_delivery': False,
        'min_rating': 0
    }
    
    recommendations = engine.recommend(user_prefs, top_n=5)
    
    print(f"\nFound {len(recommendations)} recommendations:")
    for idx, (_, restaurant) in enumerate(recommendations.iterrows(), 1):
        print(f"{idx}. {restaurant['Restaurant Name']} - "
              f"Price Range: {restaurant['Price range']}/4 - "
              f"Cost: {restaurant['Average Cost for two']:.2f} - "
              f"Similarity: {restaurant['Similarity Score']:.4f}")
    
    # Verify price ranges are close to preference
    avg_price_range = recommendations['Price range'].mean()
    print(f"\nVerification: Average price range of recommendations: {avg_price_range:.2f}/4")
    
    return recommendations


def test_feature_based_filtering(engine):
    """
    Test recommendation with feature requirements
    
    Args:
        engine: RestaurantRecommendationEngine instance
    """
    print("\n" + "="*80)
    print("TEST 4: Feature-Based Filtering (Table Booking Required)")
    print("="*80)
    
    user_prefs = {
        'cuisines': ['American'],
        'price_range': 3,
        'has_table_booking': True,
        'has_online_delivery': False,
        'min_rating': 4.0
    }
    
    recommendations = engine.recommend(user_prefs, top_n=5)
    
    print(f"\nFound {len(recommendations)} recommendations:")
    for idx, (_, restaurant) in enumerate(recommendations.iterrows(), 1):
        print(f"{idx}. {restaurant['Restaurant Name']} - "
              f"Table Booking: {'Yes' if restaurant['Has Table booking'] else 'No'} - "
              f"Rating: {restaurant['Aggregate rating']:.2f} - "
              f"Similarity: {restaurant['Similarity Score']:.4f}")
    
    # Verify table booking availability
    table_booking_count = sum(1 for _, r in recommendations.iterrows() 
                             if r['Has Table booking'])
    print(f"\nVerification: {table_booking_count}/{len(recommendations)} recommendations have table booking")
    
    return recommendations


def test_high_rating_filtering(engine):
    """
    Test recommendation with high rating threshold
    
    Args:
        engine: RestaurantRecommendationEngine instance
    """
    print("\n" + "="*80)
    print("TEST 5: High Rating Filtering (Minimum 4.5)")
    print("="*80)
    
    user_prefs = {
        'cuisines': ['Seafood'],
        'price_range': 4,
        'has_table_booking': False,
        'has_online_delivery': False,
        'min_rating': 4.5
    }
    
    recommendations = engine.recommend(user_prefs, top_n=5)
    
    print(f"\nFound {len(recommendations)} recommendations:")
    for idx, (_, restaurant) in enumerate(recommendations.iterrows(), 1):
        print(f"{idx}. {restaurant['Restaurant Name']} - "
              f"Rating: {restaurant['Aggregate rating']:.2f} - "
              f"Votes: {restaurant['Votes']} - "
              f"Similarity: {restaurant['Similarity Score']:.4f}")
    
    # Verify all recommendations meet rating threshold
    min_rating_in_results = recommendations['Aggregate rating'].min()
    print(f"\nVerification: Minimum rating in results: {min_rating_in_results:.2f}")
    print(f"All recommendations meet the 4.5 threshold: {min_rating_in_results >= 4.5}")
    
    return recommendations


def test_edge_case_no_preferences(engine):
    """
    Test edge case with no specific preferences
    
    Args:
        engine: RestaurantRecommendationEngine instance
    """
    print("\n" + "="*80)
    print("TEST 6: Edge Case - No Specific Preferences")
    print("="*80)
    
    user_prefs = {
        'cuisines': [],
        'price_range': 2,
        'has_table_booking': False,
        'has_online_delivery': False,
        'min_rating': 0
    }
    
    recommendations = engine.recommend(user_prefs, top_n=5)
    
    print(f"\nFound {len(recommendations)} recommendations:")
    for idx, (_, restaurant) in enumerate(recommendations.iterrows(), 1):
        print(f"{idx}. {restaurant['Restaurant Name']} - "
              f"Rating: {restaurant['Aggregate rating']:.2f} - "
              f"Similarity: {restaurant['Similarity Score']:.4f}")
    
    print("\nVerification: System should return top-rated restaurants when no preferences specified")
    
    return recommendations


def run_all_tests():
    """
    Run all test cases
    """
    print("="*80)
    print("RESTAURANT RECOMMENDATION SYSTEM - TESTING SUITE")
    print("="*80)
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    file_path = 'Dataset .csv'
    
    try:
        preprocessed = preprocess_data(file_path)
        
        # Initialize recommendation engine
        engine = RestaurantRecommendationEngine(
            preprocessed['df'],
            preprocessed['cuisine_vectors'],
            preprocessed['vectorizer'],
            preprocessed['scalers']
        )
        
        print(f"Data loaded successfully! Total restaurants: {len(preprocessed['df'])}")
        
        # Run all tests
        test_single_cuisine_preference(engine)
        test_multiple_cuisine_preference(engine)
        test_price_range_filtering(engine)
        test_feature_based_filtering(engine)
        test_high_rating_filtering(engine)
        test_edge_case_no_preferences(engine)
        
        print("\n" + "="*80)
        print("ALL TESTS COMPLETED")
        print("="*80)
        
    except FileNotFoundError:
        print(f"Error: Could not find dataset file '{file_path}'")
        print("Please ensure the CSV file is in the current directory.")
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    run_all_tests()

