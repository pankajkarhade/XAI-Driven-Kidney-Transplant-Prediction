# Kidney Transplant Prediction System

## Overview

This is a web-based kidney transplant prediction system that uses deep learning neural networks to predict transplant outcomes. The application provides AI-driven predictions for graft survival rates and complication risks based on donor and recipient characteristics. It features an interactive frontend interface with real-time predictions and visualization capabilities.

The system integrates TensorFlow/Keras models with a Flask web server to deliver explainable AI predictions for medical decision support in kidney transplantation scenarios.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture

**Technology Stack**: HTML5, CSS3, Vanilla JavaScript

**Design Pattern**: Single-page application with client-side form handling and AJAX-based API communication

The frontend provides an interactive form for entering donor and recipient parameters (age, blood type, HLA typing, GFR levels, medical history, comorbidities). User inputs are validated client-side before being sent to the Flask backend via REST API calls. Results are displayed dynamically without page reloads.

**Key Architectural Decision**: Use of vanilla JavaScript instead of a framework reduces complexity and bundle size for this focused application. The gradient background and responsive design provide a modern medical interface aesthetic.

### Backend Architecture

**Technology Stack**: Flask (Python web framework), TensorFlow/Keras (deep learning), NumPy/Pandas (data processing)



The Flask application serves both static HTML templates and JSON API endpoints. The core prediction logic is separated into model loading and inference functions. Global variables cache the loaded model, scaler, label encoders, and feature columns to avoid reloading on each request.

**Key Architectural Decision**: Flask was chosen for its simplicity and tight integration with Python ML libraries. CORS is enabled to support potential future deployment scenarios where frontend and backend are hosted separately.

**Model Loading Strategy**: Models and preprocessors are loaded once at application startup into global variables, providing fast inference times for subsequent requests. The system loads:
- Keras deep learning model (.keras format)
- Scikit-learn scaler (for feature normalization)
- Label encoders (for categorical feature encoding)
- Feature column definitions
- Model performance metrics

**Custom Explainability Implementation**: The application uses TensorFlow's GradientTape with Integrated Gradients to compute feature attributions. This provides explainable AI capabilities without dependency on the SHAP library. The implementation uses a zero baseline with 50 interpolation steps for computing gradients.

**SHAP Visualization Color Logic**: Feature attribution charts use context-aware color coding:
- **Graft Survival Chart** (higher is better): Green bars = features increasing survival (positive impact), Red bars = features decreasing survival (negative impact)
- **Complication Risk Chart** (lower is better): Green bars = features decreasing risk (positive impact), Red bars = features increasing risk (negative impact)

This reversed color logic for complications ensures that green always represents beneficial factors and red always represents harmful factors, regardless of the metric being predicted.

**Optional Visualization**: Matplotlib integration is optional, gracefully degrading if not available. When present, it enables SHAP visualization plots for model interpretability.

### Data Processing Pipeline

**Input Processing**: 
1. Client submits form data with donor/recipient characteristics
2. Flask endpoint receives JSON data
3. Data is transformed into pandas DataFrame
4. Categorical features are label-encoded using pre-fitted encoders
5. Numerical features are scaled using pre-fitted scaler
6. Features are arranged in the correct column order expected by the model

**Prediction Output**:
- Graft survival rate (probability)
- Complication rate (probability)
- Feature importance/attribution scores (when explainability features are enabled)

**Rationale**: This pipeline ensures consistency between training and inference by reusing the exact same preprocessing objects (scaler, encoders) that were fitted during model training.

### Model Architecture

**Type**: Deep Neural Network (TensorFlow/Keras)

**Model Format**: Saved as .keras file (TensorFlow's recommended format)

**Input Features**:
- Donor characteristics: Age, Blood Type, HLA Typing, GFR, Medical History
- Recipient characteristics: Age, Blood Type, HLA Typing, Comorbidities, Previous Transplant History

**Output Predictions**: Multi-output model predicting both survival and complication probabilities

**Rationale**: Deep learning was selected over traditional ML for its ability to capture complex non-linear relationships in medical data. The multi-output architecture allows simultaneous prediction of related outcomes.

### API Design

**Endpoint Structure**: RESTful API with JSON request/response format

**Main Endpoints**:
- `GET /` - Serves the main HTML interface
- `POST /api/predict` - Accepts patient/donor data, returns predictions

**Request Format**: JSON with structured field names matching the model's expected features

**Response Format**: JSON containing prediction results and any error messages

**Rationale**: REST API design enables easy integration with various frontends and potential mobile applications in the future.

## External Dependencies

### Python Libraries

- **Flask**: Web framework for serving the application and API endpoints
- **Flask-CORS**: Enables Cross-Origin Resource Sharing for API access
- **TensorFlow/Keras**: Deep learning framework for loading and running the neural network model
- **NumPy**: Numerical computing for array operations
- **Pandas**: Data manipulation and DataFrame operations
- **Joblib**: Loading serialized preprocessing objects (scalers, encoders)
- **Matplotlib** (optional): Visualization library for generating plots
- **SHAP** (optional/replaced): Originally intended for model explainability, now using custom TensorFlow implementation

### Frontend Dependencies

- **Google Fonts (Poppins)**: Typography for the user interface
- **Element SDK** (/_sdk/element_sdk.js): Replit-specific SDK for integration

### Model Artifacts (Expected)

The application expects pre-trained model files in a `models/` directory:
- `kidney_transplant_deep_learning_model.keras` - Main neural network model
- Scaler object (pickled scikit-learn scaler)
- Label encoder objects (pickled scikit-learn encoders)
- Feature columns definition
- Model metrics/metadata

**Note**: The application gracefully handles missing optional dependencies (matplotlib, SHAP) by disabling related features rather than failing completely.


**Rationale**: For a prediction-only application, database overhead is unnecessary. Future enhancements could add a database for storing prediction history or patient records.