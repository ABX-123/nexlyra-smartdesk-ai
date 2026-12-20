#Note: This demo uses synthetic training data

#Task 01 - BUILD A SIMPLE TICKET RISK DEMO APPLICATION

#Task 02 - Daily outcome: Create a small internal demonstration
#that accepts ticket details and displays an estimated SLA-breach
#risk with clear guidance for staff.

import streamlit as st
import pandas as pd
import joblib

#@st.cache_data #for data that might change
@st.cache_resource #for expensive objects
def load_resources():
    original_dataframe = pd.read_csv('../data/Nexlyra_SmartDesk_AI_100000x30.csv')
    ranges = original_dataframe.groupby("sentiment_label")["sentiment_score"].agg(["min", "max"])
    pipeline = joblib.load('../models/improved_pipeline_model.pkl')

    return original_dataframe, ranges, pipeline

original_dataframe, ranges, pipeline = load_resources()

#cleanly separates form elements
st.markdown('''
<style>
    div[data-testid="stSelectbox"] {
        margin-bottom: 16px;
    }
    div[data-testid="stNumberInput"] {
        margin-bottom: 16px;
    }
    div[data-testid="stToggle"] {
        margin-bottom: 16px;
    }
</style>
''', unsafe_allow_html=True)

st.title('Nexlyra SmartDesk AI')
st.write('')

st.write(':red[Disclaimer: This demo uses synthetic training data]')
st.write('')

#extract categories from categorical features (and sla_target_hours)
def feature_categories(feature: str) -> list:
    return original_dataframe[feature].dropna().unique().tolist()

#extract min and max of numeric features
def feature_min(feature: str):
    return original_dataframe[feature].min()
def feature_max(feature: str):
    return original_dataframe[feature].max()

#return the appropriate label of a sentiment score, according to the ranges in sentiment_score
def sentiment_score_to_label(ranges, score):
    if score < -1 or score > 1:
        raise ValueError('sentiment_score should be between -1 and 1')
    if score >= ranges.loc['Negative', 'min'] and score <= ranges.loc['Negative', 'max']:
        return 'Negative'
    if score > ranges.loc['Neutral', 'min'] and score < ranges.loc['Neutral', 'max']:
            return 'Neutral'
    if score >= ranges.loc['Positive', 'min'] and score <= ranges.loc['Positive', 'max']:
         return 'Positive'

#for testing how are unknown categories handled
#list = feature_categories('client_segment')
#list2 = [*list, 'SME2', 'Startup2']

#a unique form for all features was preferred over one form per feature
#it is hard to submit multiple forms through the same button
#also, it is hard to access the submitted values
with st.form('support_ticket_form'):

    client_segment = st.selectbox('Client Segment', feature_categories('client_segment'))

    client_industry = st.selectbox('Client Industry', feature_categories('client_industry'))

    service_line = st.selectbox('Service Line', feature_categories('service_line'))

    request_channel = st.selectbox('Request Channel', feature_categories('request_channel'))

    requester_role = st.selectbox('Requester Role', feature_categories('requester_role'))

    subscription_tier = st.selectbox('Subscription Tier', feature_categories('subscription_tier'))

    region = st.selectbox('Region', feature_categories('region'))

    issue_category = st.selectbox('Issue Category', feature_categories('issue_category'))

    issue_subcategory = st.selectbox('Issue Subcategory', feature_categories('issue_subcategory'))

    priority_reported = st.selectbox('Reported Priority', feature_categories('priority_reported'))

    min = feature_min('sentiment_score')
    max = feature_max('sentiment_score')
    sentiment_score = st.number_input('Sentiment Score', min_value=min, max_value=max, value=min)

    min = feature_min('attachment_count').astype(int)
    #no need for a max value I think
    attachment_count = st.number_input("Attachment Count", min_value=min, value=0)

    min = feature_min('previous_tickets_30d').astype(int)
    previous_tickets_30d = st.number_input('Previous tickets last 30 Days', min_value=min, value=min)
    #previous_tickets_30d = None

    min = feature_min('client_tenure_months').astype(int)
    client_tenure_months = st.number_input('Client Tenure Months', min_value=min, value=min)

    min = feature_min('active_projects').astype(int)
    active_projects = st.number_input('Number of Active Projects', min_value=min, value=min)

    business_impact = st.selectbox('Business Impact', feature_categories('business_impact'))

    business_hours_received = st.toggle('Received during business hours')

    sla_target_hours = st.selectbox('SLA Target Hours', sorted(feature_categories('sla_target_hours')))

    #create the submit button in the middle
    left, middle, right = st.columns(3)
    with middle:
        submitted = st.form_submit_button('Predict SLA Risk')

if submitted:

    #construct the support ticket from input features
    support_ticket = pd.DataFrame({
        'client_segment'         : [client_segment],
        'client_industry'        : [client_industry],
        'service_line'           : [service_line],
        'request_channel'        : [request_channel],
        'requester_role'         : [requester_role],
        'subscription_tier'      : [subscription_tier],
        'region'                 : [region],
        'issue_category'         : [issue_category],
        'issue_subcategory'      : [issue_subcategory],
        'priority_reported'      : [priority_reported],
        'sentiment_score'        : [sentiment_score],
        'sentiment_label'        : [sentiment_score_to_label(ranges, sentiment_score)], 
        'attachment_count'       : [attachment_count],
        'previous_tickets_30d'   : [previous_tickets_30d],
        'client_tenure_months'   : [client_tenure_months],
        'active_projects'        : [active_projects],
        'business_impact'        : [business_impact],
        'business_hours_received': [int(business_hours_received)],
        'sla_target_hours'       : [sla_target_hours], 
        'sentiment_score_missing': [0] # 0 because it is mandatory
    })

    #necessary calculations
    probs = pipeline.predict_proba(support_ticket)
    breach_prob = probs[0, 1]

    sla_breach_percentage = breach_prob*100
    st.write(f'sla breach percentage: {sla_breach_percentage:.2f}% (this is an estimate, not a guarantee)')

    threshold = 0.4
    sla_breach_class = breach_prob >= threshold
    st.write(f'sla breach: {sla_breach_class} (threshold = {threshold})')

    #Show a short suggested next step for different risk levels.
    if breach_prob >= 0 and breach_prob < 0.4:
        st.write('Low-risk ticket, processing as usual.')

    elif breach_prob >= 0.4 and breach_prob < 0.6:
        st.write('Medium-risk ticket, In standard review.')

    elif breach_prob >= 0.6 and breach_prob <= 1:
        st.write('High-risk ticket, a human review is needed!')
