# Kidney Transplant Prediction Flask Application
# Deep Learning Neural Network Model Integration

import os
import io
import base64
import numpy as np
import pandas as pd
import joblib
from flask import Flask, render_template, request, jsonify, send_file
from flask_cors import CORS
import tensorflow as tf
from tensorflow import keras

# Try to import optional visualization libraries
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available, SHAP visualizations disabled")

# Note: SHAP library not required - using TensorFlow GradientTape for attributions
SHAP_AVAILABLE = True  # Our custom implementation uses TensorFlow, not SHAP library

# Optional PDF generation (FPDF)
try:
    from fpdf import FPDF
    FPDF_AVAILABLE = True
except Exception:
    FPDF_AVAILABLE = False
# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Global variables for model and preprocessing objects
model = None
scaler = None
label_encoders = None
feature_columns = None
metrics = None

def load_model_and_preprocessors():
    """Load the trained model and all preprocessing objects"""
    global model, scaler, label_encoders, feature_columns, metrics
    
    print("\n" + "="*70)
    print("LOADING KIDNEY TRANSPLANT PREDICTION MODEL")
    print("="*70)
    
    try:
        # Load the deep learning model
        print("\n[1/5] Loading deep learning neural network...")
        model = keras.models.load_model('models/kidney_transplant_deep_learning_model.keras')
        print("✓ Model loaded successfully")
        
        # Load the feature scaler
        print("\n[2/5] Loading feature scaler...")
        scaler = joblib.load('models/feature_scaler.pkl')
        print("✓ Scaler loaded successfully")
        
        # Load label encoders
        print("\n[3/5] Loading label encoders...")
        label_encoders = joblib.load('models/label_encoders.pkl')
        print("✓ Label encoders loaded successfully")
        
        # Load feature column names
        print("\n[4/5] Loading feature columns...")
        feature_columns = joblib.load('models/feature_columns.pkl')
        print(f"✓ Feature columns loaded: {len(feature_columns)} features")
        
        # Load model metrics
        print("\n[5/5] Loading model performance metrics...")
        metrics = joblib.load('models/model_metrics.pkl')
        print("✓ Metrics loaded successfully")
        
        # Display model accuracy
        print("\n" + "="*70)
        print("MODEL ACCURACY METRICS")
        print("="*70)
        print(f"\nGraft Survival Rate Prediction:")
        print(f"  R² Score:  {metrics['graft_r2']:.4f} ({metrics['graft_r2']*100:.2f}% accuracy)")
        print(f"  RMSE:      {metrics['graft_rmse']:.4f}")
        print(f"  MAE:       {metrics['graft_mae']:.4f}")
        
        print(f"\nComplication Risk Prediction:")
        print(f"  R² Score:  {metrics['comp_r2']:.4f} ({metrics['comp_r2']*100:.2f}% accuracy)")
        print(f"  RMSE:      {metrics['comp_rmse']:.4f}")
        print(f"  MAE:       {metrics['comp_mae']:.4f}")
        
        print(f"\nAverage R² Score: {metrics['avg_r2']:.4f} ({metrics['avg_r2']*100:.2f}% accuracy)")
        
        if metrics['graft_r2'] >= 0.90 or metrics['avg_r2'] >= 0.90:
            print("\n🎉 MODEL ACHIEVES 90%+ ACCURACY TARGET!")
        
        print("="*70)
        print("\n✓ All models and preprocessors loaded successfully!")
        print("✓ Server ready to handle prediction requests!")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Error loading model: {e}")
        return False

def preprocess_input(data):
    """Preprocess input data for prediction"""
    try:
        # Extract and encode categorical features
        donor_blood_encoded = label_encoders['Donor_Blood_Type'].transform([data['Donor_Blood_Type']])[0]
        recipient_blood_encoded = label_encoders['Recipient_Blood_Type'].transform([data['Recipient_Blood_Type']])[0]
        donor_hla_encoded = label_encoders['Donor_HLA_Typing'].transform([data['Donor_HLA_Typing']])[0]
        recipient_hla_encoded = label_encoders['Recipient_HLA_Typing'].transform([data['Recipient_HLA_Typing']])[0]
        donor_medical_encoded = label_encoders['Donor_Medical_History'].transform([data['Donor_Medical_History']])[0]
        recipient_comorb_encoded = label_encoders['Recipient_Comorbidities'].transform([data['Recipient_Comorbidities']])[0]
        prev_transplant_encoded = label_encoders['Recipient_Previous_Transplant_History'].transform([data['Recipient_Previous_Transplant_History']])[0]
        
        # Calculate ABO compatibility
        abo_compat_map = {
            'O': ['O', 'A', 'B', 'AB'],
            'A': ['A', 'AB'],
            'B': ['B', 'AB'],
            'AB': ['AB']
        }
        abo_compatible = 1 if data['Recipient_Blood_Type'] in abo_compat_map.get(data['Donor_Blood_Type'], []) else 0
        
        # Calculate HLA exact match
        hla_exact_match = 1 if data['Donor_HLA_Typing'] == data['Recipient_HLA_Typing'] else 0
        
        # Calculate age difference
        age_difference = abs(float(data['Donor_Age']) - float(data['Recipient_Age']))
        
        # Calculate donor age score
        donor_age_score = 1 - (float(data['Donor_Age']) - 18) / (70 - 18)
        
        # Calculate GFR quality score
        gfr_quality_score = (float(data['Donor_GFR']) - 40) / (120 - 40)
        
        # Calculate donor is healthy flag
        donor_is_healthy = 1 if data['Donor_Medical_History'] == 'Healthy' else 0
        
        # Calculate recipient comorbidity flags
        recipient_no_comorb = 1 if data['Recipient_Comorbidities'] == 'None' else 0
        recipient_multiple_comorb = 1 if data['Recipient_Comorbidities'] == 'Both' else 0
        
        # Calculate compatibility score
        compatibility_score = abo_compatible + hla_exact_match
        
        # Create feature dictionary
        features = {
            'Donor_Age': float(data['Donor_Age']),
            'Donor_GFR': float(data['Donor_GFR']),
            'Recipient_Age': float(data['Recipient_Age']),
            'Donor_Blood_Type_encoded': donor_blood_encoded,
            'Recipient_Blood_Type_encoded': recipient_blood_encoded,
            'Donor_HLA_Typing_encoded': donor_hla_encoded,
            'Recipient_HLA_Typing_encoded': recipient_hla_encoded,
            'Donor_Medical_History_encoded': donor_medical_encoded,
            'Recipient_Comorbidities_encoded': recipient_comorb_encoded,
            'Recipient_Previous_Transplant_History_encoded': prev_transplant_encoded,
            'ABO_compatible': abo_compatible,
            'HLA_exact_match': hla_exact_match,
            'age_difference': age_difference,
            'donor_age_score': donor_age_score,
            'gfr_quality_score': gfr_quality_score,
            'donor_is_healthy': donor_is_healthy,
            'recipient_no_comorb': recipient_no_comorb,
            'recipient_multiple_comorb': recipient_multiple_comorb,
            'compatibility_score': compatibility_score
        }
        
        # Convert to array in correct order
        feature_array = np.array([[features[col] for col in feature_columns]])
        
        # Scale features
        scaled_features = scaler.transform(feature_array)
        
        return scaled_features
        
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        raise

@app.route('/')
def index():
    """Serve the main HTML page"""
    return render_template('index.html')

@app.route('/api/model_info', methods=['GET'])
def get_model_info():
    """Return model information and metrics"""
    try:
        info = {
            'model_type': 'Deep Learning Neural Network (TensorFlow/Keras)',
            'architecture': 'Multi-output regression (Graft Survival + Complication Risk)',
            'features_count': len(feature_columns) if feature_columns else 0,
            'metrics': metrics if metrics else {},
            'status': 'loaded' if model is not None else 'not_loaded'
        }
        return jsonify(info)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    """Make prediction for a patient case with SHAP explanations"""
    try:
        # Get input data
        data = request.json
        
        # Validate required fields
        required_fields = [
            'Donor_Age', 'Donor_Blood_Type', 'Donor_HLA_Typing', 'Donor_GFR', 'Donor_Medical_History',
            'Recipient_Age', 'Recipient_Blood_Type', 'Recipient_HLA_Typing', 
            'Recipient_Comorbidities', 'Recipient_Previous_Transplant_History'
        ]
        
        for field in required_fields:
            if field not in data:
                return jsonify({'error': f'Missing required field: {field}'}), 400
        
        # Validate age ranges (medically realistic transplant limits)
        donor_age = int(data['Donor_Age'])
        recipient_age = int(data['Recipient_Age'])
        
        if donor_age < 18 or donor_age > 70:
            return jsonify({
                'error': 'Please enter donor age between 18 and 70 years',
                'success': False
            }), 400
        
        if recipient_age < 18 or recipient_age > 70:
            return jsonify({
                'error': 'Please enter recipient age between 18 and 70 years',
                'success': False
            }), 400
        
        # Preprocess input
        features = preprocess_input(data)
        
        # Make prediction
        predictions = model.predict(features, verbose=0)
        graft_survival = float(predictions[0][0][0])
        complication_risk = float(predictions[1][0][0])
        
        # Prepare response matching frontend API contract
        response = {
            'success': True,
            'graft_survival': graft_survival,
            'complication_risk': complication_risk,
            'model_r2': {
                'graft': round(metrics['graft_r2'], 4),
                'complication': round(metrics['comp_r2'], 4)
            }
        }
        
        # Add SHAP explanations if available
        if SHAP_AVAILABLE and MATPLOTLIB_AVAILABLE:
            try:
                shap_data = generate_shap_explanations(features)
                if shap_data:
                    response['shap_graft'] = shap_data.get('graft', {})
                    response['shap_comp'] = shap_data.get('comp', {})
            except Exception as e:
                print(f"SHAP generation error: {e}")
                # Continue without SHAP data
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Prediction error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e), 'success': False}), 500

def generate_shap_explanations(features):
    """Generate SHAP explanations for predictions using Integrated Gradients"""
    try:
        # Feature display names (should match order of `feature_columns` used in preprocessing)
        feature_names = [
            'Donor Age', 'Donor GFR', 'Recipient Age',
            'Donor Blood Type', 'Recipient Blood Type',
            'Donor HLA', 'Recipient HLA',
            'Donor Medical History', 'Recipient Comorbidities',
            'Previous Transplant',
            'ABO Compatible', 'HLA Match', 'Age Difference',
            'Donor Age Score', 'GFR Quality', 'Donor Healthy',
            'No Comorbidities', 'Multiple Comorbidities', 'Compatibility Score'
        ]

        # Ensure features shape is (1, n_features)
        feature_values = np.array(features, dtype=np.float32)
        if feature_values.ndim == 1:
            feature_values = feature_values.reshape(1, -1)

        n_feats = feature_values.shape[1]
        if len(feature_names) != n_feats:
            if len(feature_names) > n_feats:
                feature_names = feature_names[:n_feats]
            else:
                feature_names = feature_names + [f'feat_{i}' for i in range(len(feature_names), n_feats)]

        # Use Integrated Gradients with proper baseline
        try:
            # Use zero baseline for Integrated Gradients
            baseline = np.zeros_like(feature_values)
            
            # Number of steps for integration
            m_steps = 50
            
            # Generate interpolated inputs between baseline and actual input
            alphas = np.linspace(0, 1, m_steps + 1)
            
            def compute_gradients(input_tensor, output_selector):
                """Compute gradients for a given input"""
                with tf.GradientTape() as tape:
                    tape.watch(input_tensor)
                    preds = model(input_tensor, training=False)
                    
                    # Support both list outputs and single tensor
                    if isinstance(preds, (list, tuple)):
                        if output_selector == 'graft':
                            output = preds[0]
                        else:
                            output = preds[1]
                    else:
                        if output_selector == 'graft':
                            output = preds[:, 0:1]
                        else:
                            output = preds[:, 1:2]
                
                return tape.gradient(output, input_tensor)
            
            # Compute integrated gradients for graft survival
            graft_grads = []
            for alpha in alphas:
                interpolated = baseline + alpha * (feature_values - baseline)
                interpolated_tensor = tf.convert_to_tensor(interpolated, dtype=tf.float32)
                grad = compute_gradients(interpolated_tensor, 'graft')
                if grad is not None:
                    graft_grads.append(grad.numpy())
            
            # Compute integrated gradients for complications
            comp_grads = []
            for alpha in alphas:
                interpolated = baseline + alpha * (feature_values - baseline)
                interpolated_tensor = tf.convert_to_tensor(interpolated, dtype=tf.float32)
                grad = compute_gradients(interpolated_tensor, 'comp')
                if grad is not None:
                    comp_grads.append(grad.numpy())
            
            if not graft_grads or not comp_grads:
                raise RuntimeError('Failed to compute gradients')
            
            # Average gradients and multiply by (input - baseline)
            avg_grads_graft = np.mean(graft_grads, axis=0)[0]
            avg_grads_comp = np.mean(comp_grads, axis=0)[0]
            
            # Integrated gradients attributions
            attributions_graft = (feature_values[0] - baseline[0]) * avg_grads_graft
            attributions_comp = (feature_values[0] - baseline[0]) * avg_grads_comp
            
            # Print debug info to verify different inputs produce different attributions
            print(f"\n=== SHAP Debug Info ===")
            print(f"Input features sum: {np.sum(feature_values[0]):.4f}")
            print(f"Graft attributions sum: {np.sum(attributions_graft):.4f}")
            print(f"Comp attributions sum: {np.sum(attributions_comp):.4f}")
            print(f"Top graft features: {sorted(zip(feature_names, attributions_graft), key=lambda x: abs(x[1]), reverse=True)[:3]}")
            print(f"======================\n")

            def build_plot(attributions, title, feature_values_current, lower_is_better=False):
                """Build waterfall-style plot showing feature contributions
                
                Args:
                    attributions: Feature attribution values
                    title: Plot title
                    feature_values_current: Current feature values
                    lower_is_better: If True (for complications), flip colors so negative=good, positive=bad
                """
                # Get indices sorted by absolute attribution value
                sorted_idx = np.argsort(np.abs(attributions))[::-1][:10]
                labels = [feature_names[i] for i in sorted_idx]
                vals = attributions[sorted_idx]
                feat_vals = feature_values_current[sorted_idx]
                
                # Create figure with larger size for better readability
                fig, ax = plt.subplots(figsize=(10, 7))
                
                # Create bars with colors based on positive/negative contribution
                # For graft survival: positive=green (good), negative=red (bad)
                # For complications: positive=red (bad), negative=green (good)
                if lower_is_better:
                    # Complications: positive increases risk (bad=red), negative decreases risk (good=green)
                    colors = ['#d32f2f' if v > 0 else '#2e7d32' if v < 0 else '#757575' for v in vals]
                else:
                    # Graft survival: positive increases survival (good=green), negative decreases survival (bad=red)
                    colors = ['#2e7d32' if v > 0 else '#d32f2f' if v < 0 else '#757575' for v in vals]
                bars = ax.barh(range(len(labels)), vals, color=colors, alpha=0.85, edgecolor='black', linewidth=0.5)
                
                # Add value labels on bars
                for i, (bar, val, feat_val) in enumerate(zip(bars, vals, feat_vals)):
                    width = bar.get_width()
                    label_x = width + (0.02 if width > 0 else -0.02)
                    ha = 'left' if width > 0 else 'right'
                    ax.text(label_x, bar.get_y() + bar.get_height()/2, 
                           f'{val:.4f}\n(val: {feat_val:.2f})',
                           ha=ha, va='center', fontsize=8, fontweight='bold')
                
                # Customize y-axis
                ax.set_yticks(range(len(labels)))
                ax.set_yticklabels(labels, fontsize=10)
                
                # Add zero line
                ax.axvline(x=0, color='black', linestyle='-', linewidth=1.5)
                
                # Labels and title
                ax.set_xlabel('Feature Attribution (Impact on Prediction)', fontsize=11, fontweight='bold')
                ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
                
                # Add grid for better readability
                ax.grid(axis='x', alpha=0.3, linestyle='--')
                
                plt.tight_layout()

                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=120, bbox_inches='tight', facecolor='white')
                buf.seek(0)
                plot_b64 = base64.b64encode(buf.read()).decode('utf-8')
                plt.close()

                # Return top features with their attributions (not normalized)
                top_feats = [(feature_names[i], float(attributions[i])) for i in sorted_idx]
                return plot_b64, top_feats

            plot_g, top_g = build_plot(attributions_graft, 'Feature Contributions to Graft Survival Prediction', feature_values[0], lower_is_better=False)
            plot_c, top_c = build_plot(attributions_comp, 'Feature Contributions to Complication Risk Prediction', feature_values[0], lower_is_better=True)

            return {
                'graft': {'plot': plot_g, 'top_features': top_g},
                'comp': {'plot': plot_c, 'top_features': top_c}
            }

        except Exception as ge:
            print(f"Integrated Gradients failed, falling back to input*gradient: {ge}")
            import traceback
            traceback.print_exc()
            
            # Simpler fallback: gradient * input
            input_tensor = tf.convert_to_tensor(feature_values, dtype=tf.float32)
            with tf.GradientTape(persistent=True) as tape:
                tape.watch(input_tensor)
                preds = model(input_tensor, training=False)
                
                if isinstance(preds, (list, tuple)):
                    graft_pred = preds[0]
                    comp_pred = preds[1]
                else:
                    graft_pred = preds[:, 0:1]
                    comp_pred = preds[:, 1:2]
            
            grads_graft = tape.gradient(graft_pred, input_tensor)
            grads_comp = tape.gradient(comp_pred, input_tensor)
            del tape
            
            if grads_graft is None or grads_comp is None:
                raise RuntimeError('Gradients are None')
            
            # Simple attribution: gradient * input (keep actual values, don't over-normalize)
            attributions_graft = grads_graft.numpy()[0] * feature_values[0]
            attributions_comp = grads_comp.numpy()[0] * feature_values[0]
            
            # Build plots
            def build_simple_plot(attributions, title, lower_is_better=False):
                sorted_idx = np.argsort(np.abs(attributions))[::-1][:10]
                labels = [feature_names[i] for i in sorted_idx]
                vals = attributions[sorted_idx]
                
                fig, ax = plt.subplots(figsize=(10, 6))
                # Apply same color logic as main build_plot function
                if lower_is_better:
                    colors = ['#d32f2f' if v > 0 else '#2e7d32' for v in vals]
                else:
                    colors = ['#2e7d32' if v > 0 else '#d32f2f' for v in vals]
                ax.barh(labels, vals, color=colors, alpha=0.8)
                ax.axvline(x=0, color='black', linestyle='-', linewidth=1)
                ax.set_xlabel('Attribution', fontsize=11)
                ax.set_title(title, fontsize=12, fontweight='bold')
                ax.grid(axis='x', alpha=0.3)
                plt.tight_layout()
                
                buf = io.BytesIO()
                plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
                buf.seek(0)
                plot_b64 = base64.b64encode(buf.read()).decode('utf-8')
                plt.close()
                
                top_feats = [(feature_names[i], float(attributions[i])) for i in sorted_idx]
                return plot_b64, top_feats
            
            plot_g, top_g = build_simple_plot(attributions_graft, 'Top Features - Graft Survival', lower_is_better=False)
            plot_c, top_c = build_simple_plot(attributions_comp, 'Top Features - Complication Risk', lower_is_better=True)
            
            return {
                'graft': {'plot': plot_g, 'top_features': top_g},
                'comp': {'plot': plot_c, 'top_features': top_c}
            }

    except Exception as e:
        print(f"Error generating SHAP: {e}")
        import traceback
        traceback.print_exc()
        return None

@app.route('/api/feature_options', methods=['GET'])
def get_feature_options():
    """Return available options for categorical features"""
    try:
        options = {
            'Donor_Blood_Type': [str(x) for x in label_encoders['Donor_Blood_Type'].classes_],
            'Recipient_Blood_Type': [str(x) for x in label_encoders['Recipient_Blood_Type'].classes_],
            'Donor_HLA_Typing': [str(x) for x in label_encoders['Donor_HLA_Typing'].classes_],
            'Recipient_HLA_Typing': [str(x) for x in label_encoders['Recipient_HLA_Typing'].classes_],
            'Donor_Medical_History': [str(x) for x in label_encoders['Donor_Medical_History'].classes_],
            'Recipient_Comorbidities': [str(x) for x in label_encoders['Recipient_Comorbidities'].classes_],
            'Recipient_Previous_Transplant_History': [str(x) for x in label_encoders['Recipient_Previous_Transplant_History'].classes_]
        }
        return jsonify(options)
    except Exception as e:
        return jsonify({'error': str(e)}), 500


def generate_pdf_report(patient_info, graft_pred, comp_pred, top_features):
    """Generate a simple PDF report using FPDF. Returns bytes or None if FPDF not available."""
    if not FPDF_AVAILABLE:
        return None

    try:
        pdf = FPDF()
        pdf.add_page()
        pdf.set_auto_page_break(auto=True, margin=12)

        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 12, "Kidney Transplant Prediction Report", ln=True, align="C")
        pdf.ln(6)

        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Patient Information", ln=True)
        pdf.set_font("Arial", "", 10)
        for key, value in (patient_info or {}).items():
            pdf.cell(0, 6, f"{key}: {value}", ln=True)

        pdf.ln(4)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Predictions", ln=True)
        pdf.set_font("Arial", "", 11)
        try:
            pdf.cell(0, 7, f"Graft Survival Rate: {float(graft_pred):.2%}", ln=True)
            pdf.cell(0, 7, f"Complication Risk: {float(comp_pred):.2%}", ln=True)
        except Exception:
            pdf.cell(0, 7, f"Graft Survival Rate: {graft_pred}", ln=True)
            pdf.cell(0, 7, f"Complication Risk: {comp_pred}", ln=True)

        pdf.ln(6)
        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, "Top Contributing Features", ln=True)
        pdf.set_font("Arial", "", 10)
        if top_features:
            for feat, val in top_features[:15]:
                pdf.cell(0, 6, f"{feat}: {val}", ln=True)
        else:
            pdf.cell(0, 6, "No SHAP/top-features available.", ln=True)

        pdf.ln(8)
        pdf.set_font("Arial", "I", 9)
        pdf.multi_cell(0, 5, "Note: This report is for research and educational purposes only. Clinical decisions must be made by qualified medical professionals.")

        return pdf.output(dest="S").encode("latin-1")
    except Exception as e:
        print(f"PDF generation error: {e}")
        return None


@app.route('/api/download_report', methods=['POST'])
def download_report():
    """Generate and return a PDF report for the current prediction request."""
    try:
        data = request.json or {}

        # Extract patient info (a best-effort subset of fields)
        patient_info = {
            k: v for k, v in data.items()
            if k in ['Donor_Age', 'Recipient_Age', 'Donor_GFR', 'Donor_Blood_Type', 'Recipient_Blood_Type']
        }

        graft_pred = data.get('graft_survival', 0)
        comp_pred = data.get('complication_risk', 0)

        top_features = []
        if isinstance(data.get('shap_graft'), dict):
            top_features = data['shap_graft'].get('top_features', [])

        pdf_bytes = generate_pdf_report(patient_info, graft_pred, comp_pred, top_features)
        if pdf_bytes is None:
            return jsonify({'error': 'PDF generation not available'}), 500

        return send_file(
            io.BytesIO(pdf_bytes),
            mimetype='application/pdf',
            as_attachment=True,
            download_name='kidney_transplant_report.pdf'
        )
    except Exception as e:
        print(f"Download report error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    # Load model and preprocessors at startup
    success = load_model_and_preprocessors()
    
    if success:
        print("\n" + "="*70)
        print("STARTING FLASK SERVER")
        print("="*70)
        print("\n🚀 Flask server is starting...")
        print("📍 Local URL: http://127.0.0.1:5000")
        print("📍 Network URL: http://0.0.0.0:5000")
        print("\nPress CTRL+C to quit")
        print("="*70 + "\n")
        
        # Run Flask app
        app.run(host='0.0.0.0', port=5000, debug=False)
    else:
        print("\n❌ Failed to load model. Server not started.")
        print("Please ensure model files are in the 'models/' directory.")
