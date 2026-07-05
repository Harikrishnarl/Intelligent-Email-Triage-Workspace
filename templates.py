# templates.py

RESPONSE_TEMPLATES = {
    "High": {
        "negative": "Hello,\n\nWe sincerely apologize for the inconvenience. Your issue has been escalated to our critical response team, and a representative will reach out to you within the next 30 minutes to resolve this.\n\nBest regards,\nSupport Team",
        "neutral": "Hello,\n\nThank you for bringing this to our attention. We have flagged this ticket as High Priority. Our team is actively reviewing your request and will provide an update shortly.\n\nBest regards,\nOperations Team",
        "positive": "Hello,\n\nThank you for your enthusiastic update! We are fast-tracking this transaction/request right away to keep things moving smoothly.\n\nBest regards,\nAccount Management Team"
    },
    "Medium": {
        "negative": "Hello,\n\nWe understand your frustration and are looking into the matter. We expect to have an update or solution for you within 4-6 business hours.\n\nBest regards,\nCustomer Care",
        "neutral": "Hello,\n\nThank you for contacting us. Your request has been received and assigned to a team member. We will follow up with you by tomorrow morning.\n\nBest regards,\nSupport Team",
        "positive": "Hello,\n\nThanks for reaching out! We appreciate the positive feedback and are processing your general request now.\n\nBest regards,\nSupport Team"
    },
    "Low": {
        "default": "Hello,\n\nThank you for your email. This message has been logged into our system for review. If action is required, we will get back to you within 2 business days.\n\nBest regards,\nAutomated Helpdesk"
    }
}

def get_recommendation(priority, compound_sentiment):
    if priority == "Low":
        return RESPONSE_TEMPLATES["Low"]["default"]
    
    if compound_sentiment <= -0.05:
        sentiment_key = "negative"
    elif compound_sentiment >= 0.05:
        sentiment_key = "positive"
    else:
        sentiment_key = "neutral"
        
    return RESPONSE_TEMPLATES[priority][sentiment_key]