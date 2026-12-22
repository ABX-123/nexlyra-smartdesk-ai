#Note: This demo uses synthetic training data

#Task 01 - BUILD A SIMPLE TICKET RISK DEMO APPLICATION

#Task 02 - Daily outcome: Create a small internal demonstration
#that accepts ticket details and displays an estimated SLA-breach
#risk with clear guidance for staff.

import streamlit as st

from helper_script import get_resources, HelperClass

#@st.cache_data #for serializable data (like DataFrames, API responses, lists, or numbers) where you want a fresh copy on each call,
@st.cache_resource #for shared, often unserializable objects (like ML models or database connections)
def load_resources():
    return get_resources()

try:
    helper = load_resources()
except Exception as e:
    st.error(e)
    st.stop()

#this section only helps order the priorities (no business logic)
#it will append the unknown priorities (if any) at the end
PRIORITY_ORDER = ['Low', 'Medium', 'High', 'Critical']
def ordered_priorities(options, order):
    known   = [o for o in order if o in options]
    unknown = [o for o in options if o not in order]
    return known + unknown

#this section only helps order the business impacts (no business logic)
#it will append the unknown impacts (if any) at the end
IMPACT_ORDER = ['Low', 'Moderate', 'High', 'Critical']
def ordered_impacts(options, order):
    known   = [o for o in order if o in options]
    unknown = [o for o in options if o not in order]
    return known + unknown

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

#for testing how are unknown categories handled
#list = feature_categories('client_segment')
#list2 = [*list, 'SME2', 'Startup2']

#a unique form for all features was preferred over one form per feature
#it is hard to submit multiple forms through the same button
#also, it is hard to access the submitted values
with st.form('support_ticket_form'):

    client_segment = st.selectbox('Client Segment', helper.feature_categories('client_segment'))

    client_industry = st.selectbox('Client Industry', helper.feature_categories('client_industry'))

    service_line = st.selectbox('Service Line', helper.feature_categories('service_line'))

    request_channel = st.selectbox('Request Channel', helper.feature_categories('request_channel'))

    requester_role = st.selectbox('Requester Role', helper.feature_categories('requester_role'))

    subscription_tier = st.selectbox('Subscription Tier', helper.feature_categories('subscription_tier'))

    region = st.selectbox('Region', helper.feature_categories('region'))

    issue_category = st.selectbox('Issue Category', helper.feature_categories('issue_category'))

    issue_subcategory = st.selectbox('Issue Subcategory', helper.feature_categories('issue_subcategory'))

    ordered_pr = ordered_priorities(helper.feature_categories('priority_reported'), PRIORITY_ORDER)
    priority_reported = st.selectbox('Reported Priority', ordered_pr)

    min = helper.feature_min('sentiment_score')
    max = helper.feature_max('sentiment_score')
    sentiment_score = st.number_input('Sentiment Score', min_value=min, max_value=max, value=(max+min)/2)

    min = helper.feature_min('attachment_count').astype(int)
    #no need for a max value I think
    attachment_count = st.number_input("Attachment Count", min_value=min, value=min)


    min = helper.feature_min('previous_tickets_30d').astype(int)
    previous_tickets_30d = st.number_input('Previous tickets last 30 Days', min_value=min, value=min)

    min = helper.feature_min('client_tenure_months').astype(int)
    client_tenure_months = st.number_input('Client Tenure Months', min_value=min, value=min)

    min = helper.feature_min('active_projects').astype(int)
    active_projects = st.number_input('Number of Active Projects', min_value=min, value=min)

    ordered_imp = ordered_impacts(helper.feature_categories('business_impact'), IMPACT_ORDER)
    business_impact = st.selectbox('Business Impact', ordered_imp)

    business_hours_received = st.toggle('Received during business hours')

    sla_target_hours = st.selectbox('SLA Target Hours', sorted(helper.feature_categories('sla_target_hours')))

    #create the submit button in the middle
    left, middle, right = st.columns(3)
    with middle:
        submitted = st.form_submit_button('Predict SLA Risk')

if submitted:

    #construct the raw support ticket from input features
    raw_support_ticket = {
        'client_segment'         : client_segment,
        'client_industry'        : client_industry,
        'service_line'           : service_line,
        'request_channel'        : request_channel,
        'requester_role'         : requester_role,
        'subscription_tier'      : subscription_tier,
        'region'                 : region,
        'issue_category'         : issue_category,
        'issue_subcategory'      : issue_subcategory,
        'priority_reported'      : priority_reported,
        'sentiment_score'        : sentiment_score,
        'attachment_count'       : attachment_count,
        'previous_tickets_30d'   : previous_tickets_30d,
        'client_tenure_months'   : client_tenure_months,
        'active_projects'        : active_projects,
        'business_impact'        : business_impact,
        'business_hours_received': business_hours_received,
        'sla_target_hours'       : sla_target_hours
    }

    #get and show results

    try:
        breach_prob, is_breached = helper.breach_results(raw_support_ticket)
    except Exception as e:
        st.error(e)
        st.stop()

    st.write('')
    st.write('')
    st.write(':blue[<u><b>Results:</b></u>]', unsafe_allow_html=True)

    breach_percentage = breach_prob*100
    st.write(f'-sla breach percentage: :blue[{breach_percentage:.2f}%] (this is an estimate, not a guarantee)')

    st.write(f'-sla breach: :blue[{is_breached}] (threshold = {HelperClass.threshold})')

    #show a short suggested next step for different risk levels.
    risk_level, guidance = helper.get_risk(breach_prob)
    st.write(f'-:blue[{risk_level}] ticket, ' + guidance)
