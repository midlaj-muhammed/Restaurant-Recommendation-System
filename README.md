# Restaurant Recommendation System

A content-based filtering recommendation system for restaurants based on user preferences including cuisine type, price range, and restaurant features.

## Features

- **Content-Based Filtering**: Uses cosine similarity to match user preferences with restaurant features
- **Multi-Criteria Matching**: Considers cuisine, price range, features (table booking, online delivery), and ratings
- **Flexible Preferences**: Users can specify multiple cuisines, price ranges, and feature requirements
- **Top N Recommendations**: Returns ranked recommendations with similarity scores

## Installation

1. Create a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Web Interface (Flask)

Run the Flask web application for a user-friendly web interface:

```bash
python app.py
```

Then open your browser and navigate to:
```
http://127.0.0.1:5000
```

The web interface provides:
- Interactive form for entering preferences
- Visual sliders for price range and rating
- Real-time preference display
- Beautiful restaurant cards with ratings and features
- Responsive design for mobile and desktop

### Interactive Mode (Command Line)

Run the main application for an interactive command-line experience:

```bash
python restaurant_recommender.py
```

The system will prompt you for:
- Preferred cuisines (comma-separated)
- Price range (1-4)
- Table booking requirement
- Online delivery requirement
- Minimum rating threshold
- Number of recommendations desired

### Testing

Run the test suite to verify the system works correctly:

```bash
python test_recommendations.py
```

This will test various scenarios:
- Single cuisine preference
- Multiple cuisine preferences
- Price range filtering
- Feature-based filtering
- High rating filtering
- Edge cases

### Programmatic Usage

You can also use the system programmatically:

```python
from preprocess_data import preprocess_data
from recommendation_engine import RestaurantRecommendationEngine

# Load and preprocess data
preprocessed = preprocess_data('Dataset .csv')

# Initialize recommendation engine
engine = RestaurantRecommendationEngine(
    preprocessed['df'],
    preprocessed['cuisine_vectors'],
    preprocessed['vectorizer'],
    preprocessed['scalers']
)

# Define user preferences
user_preferences = {
    'cuisines': ['Japanese', 'Sushi'],
    'price_range': 3,
    'has_table_booking': True,
    'has_online_delivery': False,
    'min_rating': 4.0
}

# Get recommendations
recommendations = engine.recommend(user_preferences, top_n=10)

# Display results
print(recommendations)
```

## File Structure

- `app.py`: Flask web application (main entry point for web interface)
- `preprocess_data.py`: Data preprocessing module (handles missing values, encoding, normalization)
- `recommendation_engine.py`: Content-based filtering recommendation engine
- `restaurant_recommender.py`: Main interactive command-line application
- `test_recommendations.py`: Testing script with various test cases
- `templates/`: HTML templates for Flask web interface
  - `base.html`: Base template with navigation and footer
  - `index.html`: Home page with preference form
  - `results.html`: Results page displaying recommendations
- `static/css/`: Custom CSS styles
  - `style.css`: Custom styling for the web interface
- `requirements.txt`: Python dependencies
- `Dataset .csv`: Restaurant dataset

## Algorithm Details

The recommendation system uses a weighted combination of similarity scores:

1. **Cuisine Similarity (40% weight)**: TF-IDF vectorization with cosine similarity
2. **Price Range Similarity (20% weight)**: Inverse distance from preferred price range
3. **Feature Similarity (20% weight)**: Binary matching for table booking and online delivery
4. **Rating Similarity (20% weight)**: Normalized rating scores above minimum threshold

Final similarity scores are calculated as a weighted sum, and restaurants are ranked accordingly.

## Dataset

The dataset contains ~9551 restaurants with the following features:
- Restaurant metadata (name, location, address)
- Cuisines (comma-separated values)
- Price information (average cost for two, price range 1-4)
- Features (table booking, online delivery)
- Ratings (aggregate rating, votes)

## API Endpoint

The Flask application also provides a JSON API endpoint for programmatic access:

**POST** `/api/recommend`

Request body:
```json
{
    "cuisines": ["Japanese", "Sushi"],
    "price_range": 3,
    "has_table_booking": true,
    "has_online_delivery": false,
    "min_rating": 4.0,
    "top_n": 10
}
```

Response:
```json
{
    "success": true,
    "recommendations": [...],
    "count": 10
}
```

