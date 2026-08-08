import sys
sys.path.insert(0, 'ai_treasury_system')
from app import app

# List all registered routes
print("Registered Flask routes:")
for rule in app.url_map.iter_rules():
    if 'fraud' in rule.rule.lower() or 'alert' in rule.rule.lower():
        print(f"  {rule.methods} {rule.rule}")

# Check if the specific route exists
fraud_details_route = None
for rule in app.url_map.iter_rules():
    if rule.rule == '/api/fraud_alerts/<int:alert_id>/details':
        fraud_details_route = rule
        break

if fraud_details_route:
    print(f"\n✓ Route found: {fraud_details_route.rule}")
    print(f"  Methods: {fraud_details_route.methods}")
    print(f"  Endpoint: {fraud_details_route.endpoint}")
else:
    print("\n✗ Route NOT found: /api/fraud_alerts/<int:alert_id>/details")
