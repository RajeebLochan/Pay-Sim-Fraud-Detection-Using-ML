import pandas as pd
import streamlit as st
import joblib

model = joblib.load('fraud_detection_model.pkl')

st.title('PaySim Fraud Detection')
st.write('Enter transaction details to predict if it is fraudulent or not.')

st.divider()

step = st.number_input('Step (Hour of Transaction)', min_value=1, max_value=744, value=1, step=1)
# main.ipynb drops every transaction to a merchant account (nameDest starting with 'M')
# before training, which removes all PAYMENT rows. The model's OneHotEncoder only knows
# these four types and raises an error for any other value, so PAYMENT is not offered.
transaction_type = st.selectbox('Transaction Type', ['CASH_IN', 'CASH_OUT', 'DEBIT', 'TRANSFER'])
amount = st.number_input('Transaction Amount', min_value=0.0, step=0.01)
oldbalanceOrg = st.number_input('Old Balance of Origin Account', min_value=0.0, step=0.01)
newbalanceOrig = st.number_input('New Balance of Origin Account', min_value=0.0, step=0.01)
oldbalanceDest = st.number_input('Old Balance of Destination Account', min_value=0.0, step=0.01)
newbalanceDest = st.number_input('New Balance of Destination Account', min_value=0.0, step=0.01)

if st.button('Predict'):
    input_data = pd.DataFrame([{
        'step': step,
        'type': transaction_type,
        'amount': amount,
        'oldbalanceOrg': oldbalanceOrg,
        'newbalanceOrig': newbalanceOrig,
        'oldbalanceDest': oldbalanceDest,
        'newbalanceDest': newbalanceDest,
        'isFlaggedFraud': 0
    }])
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0]
    
    st.divider()
    if prediction[0] == 1:
        st.error(f'🚨 **Prediction: FRAUDULENT** (Confidence: {probability[1]:.2%})')
    else:
        st.success(f'✅ **Prediction: NOT FRAUDULENT** (Confidence: {probability[0]:.2%})')

