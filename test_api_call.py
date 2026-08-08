import sys
sys.path.insert(0, 'ai_treasury_system')
from app import app, db, User, FraudAlert
from werkzeug.security import generate_password_hash

with app.app_context():
    # Create test client
    client = app.test_client()
    
    # Find a real alert ID
    alert = FraudAlert.query.first()
    if not alert:
        print("✗ No alerts found")
        sys.exit(1)
    
    alert_id = alert.id
    print(f"Testing with alert ID: {alert_id}")
    
    # First test: Try without authentication (should fail with 302 redirect)
    print("\n1. Testing without authentication:")
    response = client.get(f'/api/fraud_alerts/{alert_id}/details')
    print(f"   Status: {response.status_code}")
    if response.status_code in (302, 401):
        print("   → Correctly requires authentication")
    
    # Create a test user for authentication
    test_user = User.query.filter_by(username='test_user_check').first()
    if not test_user:
        test_user = User(
            username='test_user_check',
            email='test@check.com',
            password=generate_password_hash('test123', method='pbkdf2:sha256'),
            role='analyst',
            full_name='Test User'
        )
        db.session.add(test_user)
        db.session.commit()
    
    # Second test: Try with authenticated session
    print("\n2. Testing with authentication:")
    with client:
        client.post('/login', data={'username': 'test_user_check', 'password': 'test123'})
        response = client.get(f'/api/fraud_alerts/{alert_id}/details')
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            data = response.get_json()
            print("   ✓ Response received successfully")
            print(f"   Keys: {list(data.keys())}")
            print(f"   txn_id: {data.get('txn_id')}")
            print(f"   severity: {data.get('severity')}")
            print(f"   reason_details count: {len(data.get('reason_details', []))}")
        else:
            print(f"   ✗ Error response: {response.get_json()}")
