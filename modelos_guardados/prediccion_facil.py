
import pickle
import numpy as np

def predict_crop_result(model_path, crop_id, soil_type, seedling_stage, moi, temp, humidity):
    '''
    Predice el resultado del cultivo basado en las características de entrada
    
    Parámetros:
    -----------
    model_path : str - Ruta al modelo guardado
    crop_id : str - Tipo de cultivo (ej: 'Wheat', 'Rice', etc.)
    soil_type : str - Tipo de suelo (ej: 'Black Soil', 'Clay Soil', etc.)
    seedling_stage : str - Etapa de plántula (ej: 'Germination', 'Vegetative', etc.)
    moi : int - Índice de humedad del suelo (0-100)
    temp : int - Temperatura (°C)
    humidity : int - Humedad ambiental (%)
    
    Retorna:
    --------
    dict - Predicción y probabilidades
    '''
    # Cargar modelo
    with open(model_path, 'rb') as f:
        package = pickle.load(f)
    
    model = package['model']
    scaler = package['scaler']
    encoders = package['label_encoders']
    
    # Codificar variables categóricas
    crop_encoded = encoders['crop'].transform([crop_id])[0]
    soil_encoded = encoders['soil'].transform([soil_type])[0]
    seedling_encoded = encoders['seedling'].transform([seedling_stage])[0]
    
    # Procesar humedad
    humidity_cleaned = min(humidity, 100)
    
    # Crear características derivadas
    temp_humidity_ratio = temp / (humidity_cleaned + 1)
    moi_temp_interaction = moi * temp
    temp_squared = temp ** 2
    humidity_squared = humidity_cleaned ** 2
    moi_squared = moi ** 2
    
    # Crear array de características
    features = np.array([[
        crop_encoded, soil_encoded, seedling_encoded, moi,
        temp, humidity_cleaned, temp_humidity_ratio,
        moi_temp_interaction, temp_squared, humidity_squared, moi_squared
    ]])
    
    # Escalar
    features_scaled = scaler.transform(features)
    
    # Predicción
    prediction = model.predict(features_scaled)[0]
    
    result = {
        'prediction': 'Éxito' if prediction == 1 else 'Fracaso',
        'prediction_value': int(prediction)
    }
    
    if hasattr(model, 'predict_proba'):
        probability = model.predict_proba(features_scaled)[0]
        result['probability_fracaso'] = f"{probability[0]*100:.2f}%"
        result['probability_exito'] = f"{probability[1]*100:.2f}%"
    
    return result

# Ejemplo de uso:
if __name__ == "__main__":
    # Ejemplo de predicción
    result = predict_crop_result(
        model_path='/home/claude/modelos_guardados/best_model_Decision_Tree_20251126_003051.pkl',
        crop_id='Wheat',
        soil_type='Black Soil',
        seedling_stage='Germination',
        moi=50,
        temp=25,
        humidity=70
    )
    print("Resultado de predicción:")
    print(result)
