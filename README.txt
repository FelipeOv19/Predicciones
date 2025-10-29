-Para Ejecutar el codigo:

pip install virtualenv
pip install pandas scikit-learn fastapi uvicorn streamlit joblib
pip install -r requirements.txt
python -m venv venv
.\venv\Scripts\activate
uvicorn app:app --reload
streamlit run app_ui.py



-Para Ejecutar el código localmente:

# 1. Opcional: Crear un entorno virtual
python -m venv venv

# 2. Activar el entorno (en Windows)
.\venv\Scripts\activate
# (Si usas Mac/Linux, sería: source venv/bin/activate)

# 3. Instalar las librerías necesarias
pip install -r requirements.txt

# 4. Ejecutar la aplicación Streamlit
streamlit run streamlit_app.py

-----preguntas--------------

1) ¿Cuál es el umbral ideal para el modelo de predicción de diabetes?

R:Para el modelo de regresión logística que se ah utilizado, el umbral predeterminado para clasificar las predicciones es 0.5. Es decir, cualquier valor de probabilidad mayor o igual que 0.5 se considera "positivo" (indica que la persona tiene diabetes), y cualquier valor menor que 0.5 se considera "negativo" (indica que la persona no tiene diabetes).
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
2) ¿Cuales son los factores que más influyen en el precio de los costos asociados al seguro médico?

R: La Edad, Bmi, Si es fumador o no y el numero de hijos
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
3) Hacer un análisis comparativo de cada características de ambos modelos utilizando RandomForest.

R: Random Forest para seguro médico: Las características como smoker y BMI probablemente tendrán una alta importancia en el modelo, ya que son factores clave para el riesgo de salud y, por ende, el costo del seguro.

   Random Forest para diabetes: Características como Glucose, BMI y Age probablemente tendrán una alta importancia, ya que son factores directamente relacionados con el diagnóstico de diabetes.
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
4) ¿Qué técnica de optimización mejora el rendimiento de  ambos modelos?

R:
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
5) Explicar contexto de los datos.

R: Seguro Médico:

El dataset de seguro médico contiene información sobre las características de los pacientes y los costos asociados a su seguro médico. Los datos incluyen atributos como la edad, el índice de masa corporal (BMI), el número de hijos, si la persona es fumadora, y la región en la que vive. Estos atributos influyen en los costos de seguro médico debido a su relación con el riesgo de salud.

Diabetes:

El dataset de diabetes contiene información sobre factores de riesgo y las características de los pacientes, tales como niveles de glucosa, presión arterial, índice de masa corporal (BMI), entre otros. El objetivo es predecir si una persona tiene diabetes o no.
--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
6) Analizar el sesgo que presentan los modelos y explicar porqué.


R: Sesgo en el modelo de seguro médico: Si los datos de entrenamiento contienen un número desproporcionado de individuos de ciertas edades o de ciertas regiones, el modelo puede tener un sesgo hacia esas características. Además, las variables como smoker o region pueden sesgar el modelo si no están equilibradas entre las clases.

Sesgo en el modelo de diabetes: El modelo puede tener un sesgo si las personas con características específicas (como un BMI más alto o niveles de glucosa más altos) están desproporcionadamente representadas en el conjunto de entrenamiento. Además, el sesgo podría surgir si el modelo no maneja bien las relaciones entre las características, como la correlación entre BMI y Glucose.

Solución al sesgo:

Rebalanceo de clases: Si tienes un desbalance en las clases (por ejemplo, más personas sin diabetes que con diabetes), podrías usar técnicas de over-sampling o under-sampling.

Regularización: Técnicas como Ridge o Lasso ayudan a reducir el sobreajuste y el sesgo al regularizar los coeficientes del modelo.