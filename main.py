import os, json, base64
from google.cloud import billing_v1  # pip: google-cloud-billing

# Threshold to act on (1.0 == 100% of budget)
ALERT_THRESHOLD = float(os.getenv("ALERT_THRESHOLD", "1.0"))
TARGET_PROJECT = os.getenv("TARGET_PROJECT")  # e.g. balmy-particle-475920-q5

def stop_billing(event, context):
    """
    Trigger: Pub/Sub from Cloud Billing Budget.
    Unlinks billing for TARGET_PROJECT when budget threshold >= ALERT_THRESHOLD.
    """
    if not TARGET_PROJECT:
        print("Missing TARGET_PROJECT env var")
        return

    try:
        payload = base64.b64decode(event["data"]).decode("utf-8")
        msg = json.loads(payload)
    except Exception as e:
        print(f"Could not parse event: {e}")
        return

    # Budget notifications contain fields like:
    # - costAmount, budgetAmount
    # - alertThresholdExceeded (e.g., "1.0" for 100%)
    try:
        exceeded = float(msg.get("alertThresholdExceeded", "0"))
    except Exception:
        exceeded = 0.0

    print(f"Budget alert received: threshold_exceeded={exceeded}, raw={msg}")

    if exceeded < ALERT_THRESHOLD:
        print("Below action threshold; ignoring.")
        return

    # Unlink billing from the project (hard stop)
    name = f"projects/{TARGET_PROJECT}"
    client = billing_v1.CloudBillingClient()
    updated = client.update_project_billing_info(
        name=name,
        project_billing_info=billing_v1.ProjectBillingInfo(
            name=name,
            billing_account_name=""  # empty string disables billing
        ),
    )
    print(f"Billing disabled for {TARGET_PROJECT}. Enabled? {updated.billing_enabled}")
