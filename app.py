import pickle
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Obesity Classification App', page_icon='⚖️', layout='centered')


@st.cache_resource
def load_bundle():
    with open('models/obesity_model_bundle.pkl', 'rb') as file:
        return pickle.load(file)


def build_probability_table(model, input_scaled):
    """Membuat tabel probabilitas untuk semua model.

    Beberapa model, terutama SVM yang dilatih tanpa parameter probability=True,
    tidak menyediakan predict_proba(). Supaya tampilan web tetap konsisten,
    SVM memakai decision_function() lalu dinormalisasi dengan softmax menjadi
    skor probabilitas relatif.
    """
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(input_scaled)[0]
        classes = model.classes_
        probability_source = 'predict_proba'
    elif hasattr(model, 'decision_function'):
        decision_scores = model.decision_function(input_scaled)
        decision_scores = np.asarray(decision_scores)

        if decision_scores.ndim == 1:
            decision_scores = decision_scores.reshape(1, -1)

        scores = decision_scores[0].astype(float)
        exp_scores = np.exp(scores - np.max(scores))
        probabilities = exp_scores / exp_scores.sum()
        classes = model.classes_
        probability_source = 'decision_function_softmax'
    else:
        return None, None

    prob_df = pd.DataFrame({
        'Kelas Obesity': classes,
        'Probabilitas': probabilities
    }).sort_values('Probabilitas', ascending=False).reset_index(drop=True)

    return prob_df, probability_source


bundle = load_bundle()
scaler = bundle['scaler']
feature_mappings = bundle['feature_mappings']
feature_cols = bundle['feature_cols']
class_names = bundle['class_names']
models = bundle['models']
results = bundle['results']

options = {col: list(mapping.keys()) for col, mapping in feature_mappings.items()}

st.title('Aplikasi Web Klasifikasi Obesity')
st.write('Aplikasi ini memprediksi kategori tingkat obesitas berdasarkan data pola makan, aktivitas fisik, dan kebiasaan harian pengguna.')

with st.sidebar:
    st.header('Pilih Model')
    selected_model_name = st.selectbox('Model Machine Learning', list(models.keys()))
    st.caption(f"Akurasi data testing: {results[selected_model_name]['accuracy']:.4f}")
    with st.expander('Best Hyperparameter'):
        st.json(results[selected_model_name]['best_params'])

st.subheader('Input Data Pengguna')

col1, col2 = st.columns(2)

inputs = {}
with col1:
    inputs['Gender'] = st.selectbox('Gender', options['Gender'])
    inputs['Age'] = st.number_input('Age', value=21.0, step=1.0, format='%.2f')
    inputs['Height'] = st.number_input('Height / Tinggi Badan (meter)', value=1.70, step=0.01, format='%.2f')
    inputs['Weight'] = st.number_input('Weight / Berat Badan (kg)', value=70.0, step=1.0, format='%.2f')
    inputs['family_history'] = st.selectbox('Riwayat keluarga overweight?', options['family_history'])
    inputs['FAVC'] = st.selectbox('Sering konsumsi makanan tinggi kalori?', options['FAVC'])
    inputs['FCVC'] = st.number_input('Frekuensi konsumsi sayur (FCVC)', value=2.0, step=0.1, format='%.2f')
    inputs['NCP'] = st.number_input('Jumlah makan utama per hari (NCP)', value=3.0, step=0.1, format='%.2f')

with col2:
    inputs['CAEC'] = st.selectbox('Konsumsi makanan di antara jam makan (CAEC)', options['CAEC'])
    inputs['SMOKE'] = st.selectbox('Merokok?', options['SMOKE'])
    inputs['CH2O'] = st.number_input('Konsumsi air harian', value=2.0, step=0.1, format='%.2f')
    inputs['SCC'] = st.selectbox('Memantau konsumsi kalori?', options['SCC'])
    inputs['FAF'] = st.number_input('Frekuensi aktivitas fisik (FAF)', value=1.0, step=0.1, format='%.2f')
    inputs['TUE'] = st.number_input('Waktu penggunaan teknologi (TUE)', value=1.0, step=0.1, format='%.2f')
    inputs['CALC'] = st.selectbox('Konsumsi alkohol (CALC)', options['CALC'])
    inputs['MTRANS'] = st.selectbox('Transportasi utama (MTRANS)', options['MTRANS'])

if st.button('Prediksi Obesity', type='primary'):
    encoded_input = inputs.copy()

    for col, mapping in feature_mappings.items():
        encoded_input[col] = mapping[encoded_input[col]]

    input_df = pd.DataFrame([encoded_input])[feature_cols]
    input_scaled = scaler.transform(input_df)

    model = models[selected_model_name]
    prediction_label = model.predict(input_scaled)[0]

    st.success(f'Hasil Prediksi: {prediction_label}')

    prob_df, probability_source = build_probability_table(model, input_scaled)

    if prob_df is not None:
        st.subheader('Probabilitas Prediksi')
        st.dataframe(prob_df, use_container_width=True)

        if probability_source == 'decision_function_softmax':
            st.caption('Catatan: model SVM tidak menyimpan predict_proba(), sehingga tabel SVM dihitung dari decision_function yang dinormalisasi dengan softmax.')
    else:
        st.info('Model ini tidak menyediakan probabilitas prediksi.')

st.divider()
st.subheader('Keterangan Kelas Target')
st.write(', '.join(class_names))
