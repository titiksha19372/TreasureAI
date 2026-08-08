import sys
sys.path.insert(0, 'ai_treasury_system')
from app import app, db, FraudAlert, Transaction

with app.app_context():
    alert_count = FraudAlert.query.count()
    txn_count = Transaction.query.count()
    print(f"Fraud Alerts in DB: {alert_count}")
    print(f"Transactions in DB: {txn_count}")
    
    if alert_count > 0:
        sample_alert = FraudAlert.query.first()
        print(f"\nSample Alert ID {sample_alert.id}: txn_id={sample_alert.txn_id}, severity={sample_alert.severity}")
        
        # Check if transaction exists
        txn = Transaction.query.filter_by(txn_id=sample_alert.txn_id).first()
        print(f"Transaction Found: {txn is not None}")
