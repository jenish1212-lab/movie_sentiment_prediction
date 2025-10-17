import pandas as pd
import streamlit as st 
import pickle as pk
st.title('Movie Sentiment')

with open('LogisticRegression.pickle', 'rb') as dbfile:
    model = pk.load(dbfile)


text = st.text_input('Enter your review = ')
text_data = {'predict_sentiment':[text]}
text_data_df = pd.DataFrame(text_data)

if st.button('Predict'):
    df = pd.DataFrame({'text':[text] })

    st.dataframe(df)

    result = model.predict(text_data_df['predict_sentiment'])[0]
    if int(result) == 0:
        result = 'Negative'
    else:
        result = 'Positive'
    print(result)
    st.write(result)
    st.write('Success!')
    st.balloons()
    st.snow()

