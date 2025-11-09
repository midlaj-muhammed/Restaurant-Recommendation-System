"""
Flask Web Application for Restaurant Recommendation System
"""

from flask import Flask, render_template, request, jsonify
import os
from preprocess_data import preprocess_data
from recommendation_engine import RestaurantRecommendationEngine

app = Flask(__name__)
app.config['SECRET_KEY'] = 'restaurant-recommendation-system-secret-key'

# Global variable to store the recommendation engine
engine = None


def initialize_engine():
    """
    Initialize the recommendation engine by loading and preprocessing data
    This is called once when the app starts
    """
    global engine
    if engine is None:
        file_path = 'Dataset .csv'
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Dataset file '{file_path}' not found")
        
        print("Loading and preprocessing data...")
        preprocessed = preprocess_data(file_path)
        
        engine = RestaurantRecommendationEngine(
            preprocessed['df'],
            preprocessed['cuisine_vectors'],
            preprocessed['vectorizer'],
            preprocessed['scalers']
        )
        print(f"Data loaded successfully! Total restaurants: {len(preprocessed['df'])}")
    
    return engine


@app.route('/')
def index():
    """
    Home page with preference form
    """
    global engine
    if engine is None:
        engine = initialize_engine()
    
    # Get available cuisines for suggestions
    available_cuisines = engine.get_available_cuisines()
    
    return render_template('index.html', cuisines=available_cuisines)


@app.route('/recommend', methods=['POST'])
def recommend():
    """
    Handle form submission and return recommendations
    """
    global engine
    if engine is None:
        engine = initialize_engine()
    
    try:
        # Get form data
        cuisines_input = request.form.get('cuisines', '').strip()
        price_range = request.form.get('price_range', '2')
        has_table_booking = request.form.get('has_table_booking') == 'on'
        has_online_delivery = request.form.get('has_online_delivery') == 'on'
        min_rating = request.form.get('min_rating', '0')
        top_n = request.form.get('top_n', '10')
        
        # Parse cuisines (comma-separated)
        if cuisines_input:
            cuisines = [c.strip() for c in cuisines_input.split(',') if c.strip()]
        else:
            cuisines = []
        
        # Convert to appropriate types
        try:
            price_range = int(price_range)
            if price_range < 1 or price_range > 4:
                price_range = 2
        except ValueError:
            price_range = 2
        
        try:
            min_rating = float(min_rating)
            if min_rating < 0 or min_rating > 5:
                min_rating = 0
        except ValueError:
            min_rating = 0
        
        try:
            top_n = int(top_n)
            if top_n < 1 or top_n > 50:
                top_n = 10
        except ValueError:
            top_n = 10
        
        # Create user preferences dictionary
        user_preferences = {
            'cuisines': cuisines,
            'price_range': price_range,
            'has_table_booking': has_table_booking,
            'has_online_delivery': has_online_delivery,
            'min_rating': min_rating
        }
        
        # Get recommendations
        recommendations = engine.recommend(user_preferences, top_n=top_n)
        
        # Convert DataFrame to list of dictionaries for template
        recommendations_list = recommendations.to_dict('records')
        
        return render_template(
            'results.html',
            recommendations=recommendations_list,
            user_preferences=user_preferences,
            top_n=top_n
        )
    
    except Exception as e:
        error_message = f"An error occurred: {str(e)}"
        return render_template('index.html', error=error_message, cuisines=engine.get_available_cuisines())


@app.route('/api/recommend', methods=['POST'])
def api_recommend():
    """
    JSON API endpoint for recommendations
    """
    global engine
    if engine is None:
        engine = initialize_engine()
    
    try:
        data = request.get_json()
        
        user_preferences = {
            'cuisines': data.get('cuisines', []),
            'price_range': data.get('price_range', 2),
            'has_table_booking': data.get('has_table_booking', False),
            'has_online_delivery': data.get('has_online_delivery', False),
            'min_rating': data.get('min_rating', 0)
        }
        
        top_n = data.get('top_n', 10)
        
        recommendations = engine.recommend(user_preferences, top_n=top_n)
        recommendations_list = recommendations.to_dict('records')
        
        return jsonify({
            'success': True,
            'recommendations': recommendations_list,
            'count': len(recommendations_list)
        })
    
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        }), 400


if __name__ == '__main__':
    # Initialize engine on startup
    try:
        initialize_engine()
        print("Flask application starting...")
        print("Visit http://127.0.0.1:5000 to use the recommendation system")
        app.run(debug=True, host='0.0.0.0', port=5000)
    except Exception as e:
        print(f"Error initializing application: {str(e)}")
        import traceback
        traceback.print_exc()

