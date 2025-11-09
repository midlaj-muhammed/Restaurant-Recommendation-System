"""
Quick test script to verify Flask app works correctly
"""

from app import app, initialize_engine

def test_flask_app():
    """Test Flask app initialization"""
    print("Testing Flask app initialization...")
    try:
        engine = initialize_engine()
        print("✓ Engine initialized successfully")
        print("✓ Flask app ready")
        print(f"✓ Available routes: {[rule.rule for rule in app.url_map.iter_rules() if rule.rule != '/static/<path:filename>']}")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = test_flask_app()
    exit(0 if success else 1)

