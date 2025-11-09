"""
Main Restaurant Recommendation Application
Integrates preprocessing and recommendation engine with user interface
"""

import sys
from preprocess_data import preprocess_data
from recommendation_engine import RestaurantRecommendationEngine


def display_recommendations(recommendations):
    """
    Display recommendations in a formatted way
    
    Args:
        recommendations: DataFrame with recommendations
    """
    print("\n" + "="*80)
    print("RESTAURANT RECOMMENDATIONS")
    print("="*80)
    
    if len(recommendations) == 0:
        print("No recommendations found. Try adjusting your preferences.")
        return
    
    for idx, (_, restaurant) in enumerate(recommendations.iterrows(), 1):
        print(f"\n{idx}. {restaurant['Restaurant Name']}")
        print(f"   Location: {restaurant['City']}")
        print(f"   Cuisines: {restaurant['Cuisines']}")
        print(f"   Price Range: {'$' * int(restaurant['Price range'])} "
              f"({restaurant['Price range']}/4)")
        print(f"   Average Cost for Two: {restaurant['Currency']} {restaurant['Average Cost for two']:.2f}")
        print(f"   Rating: {restaurant['Aggregate rating']:.2f}/5.0 ({restaurant['Votes']} votes)")
        
        features = []
        if restaurant['Has Table booking']:
            features.append("Table Booking")
        if restaurant['Has Online delivery']:
            features.append("Online Delivery")
        
        if features:
            print(f"   Features: {', '.join(features)}")
        else:
            print(f"   Features: None")
        
        print(f"   Similarity Score: {restaurant['Similarity Score']:.4f}")
        print("-" * 80)


def get_user_preferences(engine):
    """
    Get user preferences through interactive input
    
    Args:
        engine: RestaurantRecommendationEngine instance
        
    Returns:
        Dictionary of user preferences
    """
    print("\n" + "="*80)
    print("RESTAURANT RECOMMENDATION SYSTEM")
    print("="*80)
    print("\nPlease provide your preferences:")
    
    # Get available cuisines
    available_cuisines = engine.get_available_cuisines()
    
    # Cuisine preferences
    print(f"\nAvailable cuisines (sample): {', '.join(available_cuisines[:20])}...")
    print("Enter your preferred cuisines (comma-separated, or press Enter to skip):")
    cuisine_input = input("> ").strip()
    
    if cuisine_input:
        cuisines = [c.strip() for c in cuisine_input.split(',')]
    else:
        cuisines = []
    
    # Price range
    print("\nEnter preferred price range (1-4, where 1=budget, 4=expensive):")
    print("Press Enter for no preference (default: 2):")
    price_input = input("> ").strip()
    
    if price_input:
        try:
            price_range = int(price_input)
            if price_range < 1 or price_range > 4:
                print("Invalid price range. Using default: 2")
                price_range = 2
        except ValueError:
            print("Invalid input. Using default: 2")
            price_range = 2
    else:
        price_range = 2
    
    # Table booking
    print("\nDo you require table booking? (y/n, default: n):")
    table_booking = input("> ").strip().lower() == 'y'
    
    # Online delivery
    print("\nDo you require online delivery? (y/n, default: n):")
    online_delivery = input("> ").strip().lower() == 'y'
    
    # Minimum rating
    print("\nEnter minimum rating threshold (0-5, default: 0):")
    rating_input = input("> ").strip()
    
    if rating_input:
        try:
            min_rating = float(rating_input)
            if min_rating < 0 or min_rating > 5:
                print("Invalid rating. Using default: 0")
                min_rating = 0
        except ValueError:
            print("Invalid input. Using default: 0")
            min_rating = 0
    else:
        min_rating = 0
    
    # Number of recommendations
    print("\nHow many recommendations would you like? (default: 10):")
    top_n_input = input("> ").strip()
    
    if top_n_input:
        try:
            top_n = int(top_n_input)
            if top_n < 1:
                top_n = 10
        except ValueError:
            top_n = 10
    else:
        top_n = 10
    
    return {
        'cuisines': cuisines,
        'price_range': price_range,
        'has_table_booking': table_booking,
        'has_online_delivery': online_delivery,
        'min_rating': min_rating,
        'top_n': top_n
    }


def main():
    """
    Main function to run the restaurant recommendation system
    """
    # File path
    file_path = 'Dataset .csv'
    
    print("Loading and preprocessing data...")
    try:
        # Preprocess data
        preprocessed = preprocess_data(file_path)
        
        # Initialize recommendation engine
        engine = RestaurantRecommendationEngine(
            preprocessed['df'],
            preprocessed['cuisine_vectors'],
            preprocessed['vectorizer'],
            preprocessed['scalers']
        )
        
        print("Data loaded successfully!")
        print(f"Total restaurants in dataset: {len(preprocessed['df'])}")
        
        # Get user preferences
        user_prefs = get_user_preferences(engine)
        
        # Extract top_n from preferences
        top_n = user_prefs.pop('top_n')
        
        # Get recommendations
        print("\nGenerating recommendations...")
        recommendations = engine.recommend(user_prefs, top_n=top_n)
        
        # Display recommendations
        display_recommendations(recommendations)
        
        # Ask if user wants another search
        print("\nWould you like to search again? (y/n):")
        if input("> ").strip().lower() == 'y':
            main()
        else:
            print("\nThank you for using the Restaurant Recommendation System!")
            
    except FileNotFoundError:
        print(f"Error: Could not find dataset file '{file_path}'")
        print("Please ensure the CSV file is in the current directory.")
        sys.exit(1)
    except Exception as e:
        print(f"Error: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

