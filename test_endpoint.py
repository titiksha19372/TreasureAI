import sys
sys.path.insert(0, 'ai_treasury_system')
from app import app, db, FraudAlert, build_fraud_alert_details
import json

with app.app_context():
    alert = FraudAlert.query.first()
    if alert:
        try:
            details = build_fraud_alert_details(alert)
            print("✓ build_fraud_alert_details() executed successfully")
            print(f"✓ Keys in response: {list(details.keys())}")
            print(f"✓ Transaction data present: {details.get('transaction') is not None}")
            print(f"✓ Reason details count: {len(details.get('reason_details', []))}")
        except Exception as e:
            print(f"✗ Error in build_fraud_alert_details: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("✗ No alerts found in database")
