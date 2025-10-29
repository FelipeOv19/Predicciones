import streamlit as st
import pandas as pd
import joblib
import numpy as np

# --- Carga de Modelos ---
# Usamos st.cache_resource para que los modelos se carguen solo una vez
@st.cache_resource
def load_models():
    """Carga los modelos y las columnas desde los archivos .joblib"""
    try:
        ins_model = joblib.load('insurance_model.joblib')
        dia_model = joblib.load('diabetes_model.joblib')
        model_columns = joblib.load('model_columns.joblib')
        return ins_model, dia_model, model_columns
    except FileNotFoundError:
        st.error("Error: No se encontraron los archivos de modelo (.joblib). Asegúrate de que 'insurance_model.joblib', 'diabetes_model.joblib' y 'model_columns.joblib' estén en la misma carpeta.")
        return None, None, None

ins_model, dia_model, model_columns = load_models()
# -------------------------

# Título de la aplicación
st.title('Predicción de Seguro Médico y Diabetes')

# Pestañas para seleccionar el modelo
tab1, tab2 = st.tabs(["💵 Seguro Médico", "🧪 Diabetes"])

# --- Interfaz para seguro médico ---
with tab1:
    st.subheader("Estimación de Costo Anual del Seguro Médico")
    
    # Verificamos que el modelo se haya cargado
    if ins_model and model_columns:
        # Inputs del usuario
        age = st.number_input("Edad", 18, 100, 30, key="age_input")
        bmi = st.number_input("Índice de Masa Corporal (BMI)", 10.0, 60.0, 25.0, key="bmi_input")
        children = st.number_input("Número de Hijos", 0, 10, 0, key="children_input")
        
        # Corregimos la entrada: la UI muestra "Si"/"No", el modelo espera "yes"/"no"
        smoker_option = st.selectbox("¿Fumador?", ["Si", "No"], key="smoker_input")
        
        # Usamos las regiones correctas que espera el modelo
        region = st.selectbox("Región", ["northeast", "northwest", "southeast", "southwest"], key="region_input")

        if st.button("Calcular Costo"):
            # --- Lógica de Predicción (de app.py) ---
            
            # Convertir 'Si'/'No' a 'yes'/'no'
            smoker_value = 'yes' if smoker_option == 'Si' else 'no'

            # Crear el DataFrame para la predicción
            features_df = pd.DataFrame([{
                'age': age,
                'bmi': bmi,
                'children': children,
                'smoker': smoker_value,
                'region': region
            }])

            # Aplicar One-Hot Encoding (igual que en train_models.py y app.py)
            features_processed = pd.get_dummies(features_df, drop_first=True)
            
            # [cite_start]Reordenar columnas para que coincidan con el modelo entrenado [cite: 1]
            features_final = features_processed.reindex(columns=model_columns, fill_value=0)

            # Hacer la predicción
            prediction = ins_model.predict(features_final)
            st.success(f"El costo estimado del seguro es: ${prediction[0]:.2f}")
    else:
        st.warning("El modelo de seguro médico no está disponible.")

# --- Interfaz para predicción de diabetes ---
with tab2:
    st.subheader("Predicción de Diabetes")
    
    # Verificamos que el modelo se haya cargado
    if dia_model:
        # Inputs del usuario
        pregnancies = st.number_input("Número de Embarazos", 0, 10, 1, key="pregnancies_input")
        glucose = st.number_input("Nivel de Glucosa", 0.0, 200.0, 100.0, key="glucose_input")
        blood_pressure = st.number_input("Presión Arterial", 0.0, 200.0, 80.0, key="blood_pressure_input")
        skin_thickness = st.number_input("Grosor de la Piel", 0.0, 100.0, 20.0, key="skin_thickness_input")
        insulin = st.number_input("Nivel de Insulina", 0.0, 1000.0, 50.0, key="insulin_input")
        bmi_diabetes = st.number_input("Índice de Masa Corporal (BMI)", 10.0, 60.0, 25.0, key="diabetes_bmi_input")
        diabetes_pedigree = st.number_input("Función de Pedigrí de Diabetes", 0.0, 2.5, 0.5, key="diabetes_pedigree_input")
        age_diabetes = st.number_input("Edad", 18, 100, 30, key="diabetes_age_input")

        if st.button("Predecir Diabetes"):
            # --- Lógica de Predicción (de app.py) ---
            
            # Crear el DataFrame para la predicción
            features_df = pd.DataFrame([{
                'Pregnancies': pregnancies, 
                'Glucose': glucose, 
                'BloodPressure': blood_pressure,
                'SkinThickness': skin_thickness, 
                'Insulin': insulin, 
                'BMI': bmi_diabetes,
                'DiabetesPedigreeFunction': diabetes_pedigree, 
                'Age': age_diabetes
            }])

            # Hacer la predicción
            prediction = dia_model.predict(features_df)
            
            if prediction[0] == 1:
                st.error("Predicción de Diabetes: Positivo")
            else:
                st.success("Predicción de Diabetes: Negativo")
    else:
        st.warning("El modelo de diabetes no está disponible.")