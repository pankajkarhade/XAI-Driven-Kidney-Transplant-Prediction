// Flask API Integration for Kidney Transplant Predictor
// This script overrides the default prediction functions to use Flask backend

// Store prediction data for PDF download
window.predictionData = null;
window.inputData = null;

// Override recalculateRisk function
async function recalculateRisk() {
    // Get input values
    const donorAge = parseInt(document.getElementById('donor-age').value);
    const recipientAge = parseInt(document.getElementById('recipient-age').value);
    const donorGFR = parseInt(document.getElementById('donor-gfr').value);
    const recipientComorbidities = document.getElementById('recipient-comorbidities').value;
    const previousTransplant = document.getElementById('previous-transplant').value;
    const donorBloodType = document.getElementById('donor-blood-type').value;
    const recipientBloodType = document.getElementById('recipient-blood-type').value;
    const donorHLA = document.getElementById('donor-hla').value;
    const recipientHLA = document.getElementById('recipient-hla').value;
    const donorHistory = document.getElementById('donor-history').value;

    // Prepare data for API
    const requestData = {
        Donor_Age: donorAge,
        Donor_Blood_Type: donorBloodType,
        Donor_HLA_Typing: donorHLA,
        Donor_GFR: donorGFR,
        Donor_Medical_History: donorHistory,
        Recipient_Age: recipientAge,
        Recipient_Blood_Type: recipientBloodType,
        Recipient_HLA_Typing: recipientHLA,
        Recipient_Comorbidities: recipientComorbidities,
        Recipient_Previous_Transplant_History: previousTransplant
    };

    // Get result elements
    const survivalEl = document.getElementById('survival-rate');
    const compEl = document.getElementById('complication-rate');
    
    try {
        // Show loading indicator
        survivalEl.textContent = 'Loading...';
        compEl.textContent = 'Loading...';

        // Call Flask API for predictions
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestData)
        });

        if (!response.ok) {
            throw new Error('Prediction failed');
        }

        const data = await response.json();
        
        // Store prediction data globally for PDF download
        window.predictionData = data;
        window.inputData = requestData;
        
        // Update results
        const survivalRate = (data.graft_survival * 100).toFixed(1);
        const complicationRate = (data.complication_risk * 100).toFixed(1);
        
        survivalEl.textContent = `${survivalRate}%`;
        compEl.textContent = `${complicationRate}%`;

        // Update visualizations - use SHAP if available, otherwise use fallback
        if (data.shap_graft && data.shap_graft.plot) {
            updateSHAPVisualization('survival-contributions', data.shap_graft);
        } else {
            // Fallback: Show heuristic factor contributions
            updateFallbackContributions(requestData);
        }
        
        if (data.shap_comp && data.shap_comp.plot) {
            updateSHAPVisualization('complication-contributions', data.shap_comp);
        }

        // Update XAI chart with SHAP values from graft prediction
        if (data.shap_graft && data.shap_graft.top_features) {
            updateXAIChartWithSHAP(data.shap_graft.top_features);
        } else {
            // Fallback: Show heuristic XAI factors
            updateFallbackXAIChart(requestData);
        }
        
        console.log('Prediction successful:', data);
    } catch (error) {
        console.error('Error:', error);
        survivalEl.textContent = 'Error';
        compEl.textContent = 'Error';
        alert('Prediction failed. Please check your inputs and try again.');
    }
}

function updateSHAPVisualization(containerId, shapData) {
    const container = document.getElementById(containerId);
    if (!container) return;
    
    // Display SHAP plot image if available
    if (shapData.plot) {
        container.innerHTML = `
            <div style="background: white; padding: 1rem; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1);">
                <img src="data:image/png;base64,${shapData.plot}" 
                     style="max-width: 100%; height: auto;" 
                     alt="SHAP Feature Importance"/>
            </div>
        `;
    }
}

function updateXAIChartWithSHAP(topFeatures) {
    const container = document.getElementById('xai-chart');
    if (!container) return;
    
    container.innerHTML = '';
    
    // Create scale
    const scaleDiv = document.createElement('div');
    scaleDiv.style.cssText = 'display: flex; justify-content: space-between; margin-bottom: 1rem; font-size: 0.8rem; color: #666;';
    
    // Find min/max for scale
    const values = topFeatures.map(f => f[1]);
    const maxAbs = Math.max(...values.map(v => Math.abs(v)));
    scaleDiv.innerHTML = `<span>-${maxAbs.toFixed(2)}</span><span>0</span><span>+${maxAbs.toFixed(2)}</span>`;
    container.appendChild(scaleDiv);
    
    // Display top features
    topFeatures.forEach(([featureName, featureValue]) => {
        const factorDiv = document.createElement('div');
        factorDiv.style.cssText = 'display: flex; align-items: center; margin-bottom: 0.5rem; font-size: 0.9rem;';
        
        const barWidth = Math.abs(featureValue) / maxAbs * 40; // Max 40% width
        const isPositive = featureValue >= 0;
        
        factorDiv.innerHTML = `
            <div style="flex: 1; text-align: right; padding-right: 1rem; font-weight: 500;">${featureName}</div>
            <div style="width: 40%; position: relative; height: 24px; background: #f0f0f0; border-radius: 12px;">
                <div style="
                    position: absolute;
                    ${isPositive ? 'left: 50%' : 'right: 50%'};
                    top: 0;
                    height: 100%;
                    width: ${barWidth}%;
                    background: ${isPositive ? 'linear-gradient(90deg, #2e7d32, #66bb6a)' : 'linear-gradient(90deg, #d32f2f, #ef5350)'};
                    border-radius: 12px;
                "></div>
                <div style="position: absolute; ${isPositive ? 'right: -60px' : 'left: -60px'}; top: 50%; transform: translateY(-50%); font-weight: 600; color: ${isPositive ? '#2e7d32' : '#d32f2f'};">
                    ${featureValue > 0 ? '+' : ''}${featureValue.toFixed(4)}
                </div>
            </div>
        `;
        
        container.appendChild(factorDiv);
    });
}

// Override downloadPDF function
async function downloadPDF() {
    if (!window.predictionData || !window.inputData) {
        alert('Please run a prediction first before downloading the report.');
        return;
    }

    try {
        const requestData = {
            ...window.inputData,
            graft_survival: window.predictionData.graft_survival,
            complication_risk: window.predictionData.complication_risk,
            shap_graft: window.predictionData.shap_graft
        };

        const response = await fetch('/api/download_report', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify(requestData)
        });

        if (!response.ok) {
            throw new Error('PDF generation failed');
        }

        // Download the PDF
        const blob = await response.blob();
        const url = window.URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `kidney_transplant_report_${new Date().toISOString().split('T')[0]}.pdf`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        window.URL.revokeObjectURL(url);
        
        console.log('PDF report downloaded successfully');
    } catch (error) {
        console.error('Error downloading PDF:', error);
        alert('Failed to generate PDF report. Please try again.');
    }
}

// Fallback visualization functions (when SHAP is not available)
function updateFallbackContributions(inputs) {
    // Generate survival contribution factors based on input values
    const survivalFactors = [
        { label: `ABO compatibility`, value: isABOCompatible(inputs.Donor_Blood_Type, inputs.Recipient_Blood_Type) ? '+4.5%' : '-1.5%', positive: isABOCompatible(inputs.Donor_Blood_Type, inputs.Recipient_Blood_Type) },
        { label: `HLA typing (${inputs.Donor_HLA_Typing} vs ${inputs.Recipient_HLA_Typing})`, value: inputs.Donor_HLA_Typing === inputs.Recipient_HLA_Typing ? '+3.0%' : '+1.5%', positive: true },
        { label: `Donor history (${inputs.Donor_Medical_History})`, value: inputs.Donor_Medical_History === 'Healthy' ? '+2.0%' : '-1.0%', positive: inputs.Donor_Medical_History === 'Healthy' },
        { label: `Recipient comorbidities (${inputs.Recipient_Comorbidities || 'None'})`, value: !inputs.Recipient_Comorbidities || inputs.Recipient_Comorbidities === 'None' ? '+1.0%' : '-2.0%', positive: !inputs.Recipient_Comorbidities || inputs.Recipient_Comorbidities === 'None' }
    ];

    // Generate complication contribution factors
    const complicationFactors = [
        { label: `ABO compatibility`, value: isABOCompatible(inputs.Donor_Blood_Type, inputs.Recipient_Blood_Type) ? '-3.5%' : '+1.5%', positive: isABOCompatible(inputs.Donor_Blood_Type, inputs.Recipient_Blood_Type) },
        { label: `HLA typing (${inputs.Donor_HLA_Typing} vs ${inputs.Recipient_HLA_Typing})`, value: inputs.Donor_HLA_Typing === inputs.Recipient_HLA_Typing ? '-2.0%' : '-1.2%', positive: true },
        { label: `Donor history (${inputs.Donor_Medical_History})`, value: inputs.Donor_Medical_History === 'Healthy' ? '-1.6%' : '+1.0%', positive: inputs.Donor_Medical_History === 'Healthy' },
        { label: `Recipient comorbidities (${inputs.Recipient_Comorbidities || 'None'})`, value: !inputs.Recipient_Comorbidities || inputs.Recipient_Comorbidities === 'None' ? '-0.8%' : '+2.5%', positive: !inputs.Recipient_Comorbidities || inputs.Recipient_Comorbidities === 'None' }
    ];

    renderFactorChart('survival-contributions', survivalFactors);
    renderFactorChart('complication-contributions', complicationFactors);
}

function renderFactorChart(containerId, factors) {
    const container = document.getElementById(containerId);
    if (!container) return;
    
    container.innerHTML = '';
    
    factors.forEach(factor => {
        const factorBar = document.createElement('div');
        factorBar.style.cssText = 'display: flex; align-items: center; margin-bottom: 0.75rem; font-size: 0.9rem;';
        
        const valueNum = parseFloat(factor.value);
        const barWidth = Math.abs(valueNum) * 5;
        
        factorBar.innerHTML = `
            <div style="flex: 1; text-align: right; padding-right: 1rem; font-weight: 500;">${factor.label}</div>
            <div style="width: 150px; position: relative; height: 20px; background: #f0f0f0; border-radius: 10px;">
                <div style="
                    position: absolute;
                    ${factor.positive ? 'left: 50%' : 'right: 50%'};
                    top: 0;
                    height: 100%;
                    width: ${barWidth}%;
                    background: ${factor.positive ? 'linear-gradient(90deg, #2e7d32, #66bb6a)' : 'linear-gradient(90deg, #d32f2f, #ef5350)'};
                    border-radius: 10px;
                "></div>
            </div>
            <div style="width: 60px; text-align: left; padding-left: 0.5rem; font-weight: 600; color: ${factor.positive ? '#2e7d32' : '#d32f2f'};">
                ${factor.value}
            </div>
        `;
        
        container.appendChild(factorBar);
    });
}

function updateFallbackXAIChart(inputs) {
    const xaiFactors = [
        { label: `Donor GFR (${inputs.Donor_GFR})`, value: inputs.Donor_GFR > 90 ? 5 : -3 },
        { label: `Recipient age (${inputs.Recipient_Age})`, value: inputs.Recipient_Age < 50 ? 5 : -3 },
        { label: `Donor age (${inputs.Donor_Age})`, value: inputs.Donor_Age < 40 ? 4 : -2 },
        { label: `ABO compatible`, value: isABOCompatible(inputs.Donor_Blood_Type, inputs.Recipient_Blood_Type) ? 4 : -2 },
        { label: `HLA match`, value: inputs.Donor_HLA_Typing === inputs.Recipient_HLA_Typing ? 3 : 0 }
    ];

    renderXAIChart('xai-chart', xaiFactors);
}

function renderXAIChart(containerId, factors) {
    const container = document.getElementById(containerId);
    if (!container) return;
    
    container.innerHTML = '';
    
    const maxValue = Math.max(...factors.map(f => Math.abs(f.value)));
    
    factors.forEach(factor => {
        const factorDiv = document.createElement('div');
        factorDiv.style.cssText = 'display: flex; align-items: center; margin-bottom: 0.75rem; font-size: 0.9rem;';
        
        const barWidth = (Math.abs(factor.value) / maxValue) * 40;
        const isPositive = factor.value >= 0;
        
        factorDiv.innerHTML = `
            <div style="flex: 1; text-align: right; padding-right: 1rem; font-weight: 500;">${factor.label}</div>
            <div style="width: 40%; position: relative; height: 24px; background: #f0f0f0; border-radius: 12px;">
                <div style="
                    position: absolute;
                    ${isPositive ? 'left: 50%' : 'right: 50%'};
                    top: 0;
                    height: 100%;
                    width: ${barWidth}%;
                    background: ${isPositive ? 'linear-gradient(90deg, #2e7d32, #66bb6a)' : 'linear-gradient(90deg, #d32f2f, #ef5350)'};
                    border-radius: 12px;
                "></div>
            </div>
            <div style="width: 50px; text-align: center; font-weight: 600; color: ${isPositive ? '#2e7d32' : '#d32f2f'};">
                ${factor.value > 0 ? '+' : ''}${factor.value}
            </div>
        `;
        
        container.appendChild(factorDiv);
    });
}

function isABOCompatible(donorType, recipientType) {
    const compatMap = {
        'O': ['O', 'A', 'B', 'AB'],
        'A': ['A', 'AB'],
        'B': ['B', 'AB'],
        'AB': ['AB']
    };
    return compatMap[donorType]?.includes(recipientType) || false;
}

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    console.log('Flask API Integration loaded');
    // Run initial prediction
    setTimeout(() => {
        recalculateRisk();
    }, 500);
});
