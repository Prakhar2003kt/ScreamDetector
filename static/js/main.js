document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('uploadForm');
    const results = document.getElementById('results');
    const resultAlert = document.getElementById('resultAlert');
    const resultText = document.getElementById('resultText');
    const confidenceText = document.getElementById('confidenceText');
    const errorDiv = document.getElementById('error');
    const analyzeBtn = document.getElementById('analyzeBtn');

    form.addEventListener('submit', async function(e) {
        e.preventDefault();
        
        const fileInput = document.getElementById('audioFile');
        const file = fileInput.files[0];
        
        if (!file) {
            showError('Please select an audio file');
            return;
        }

        const formData = new FormData();
        formData.append('audio', file);

        try {
            analyzeBtn.disabled = true;
            analyzeBtn.innerHTML = '<i class="fa fa-spinner fa-spin"></i> Analyzing...';
            
            const response = await fetch('/analyze', {
                method: 'POST',
                body: formData
            });

            const data = await response.json();

            if (response.ok) {
                showResults(data);
            } else {
                showError(data.error || 'An error occurred during analysis');
            }
        } catch (error) {
            showError('Network error or server unavailable');
        } finally {
            analyzeBtn.disabled = false;
            analyzeBtn.innerHTML = '<i class="fa fa-analyze"></i> Analyze Audio';
        }
    });

    function showResults(data) {
        errorDiv.classList.add('d-none');
        results.classList.remove('d-none');
        
        const isScream = data.result;
        resultAlert.className = `alert ${isScream ? 'alert-danger' : 'alert-success'}`;
        
        resultText.textContent = isScream ? 
            '⚠️ Scream Detected!' : 
            '✅ No Scream Detected';
        
        confidenceText.textContent = `Confidence: ${(data.confidence * 100).toFixed(2)}%`;
    }

    function showError(message) {
        results.classList.add('d-none');
        errorDiv.classList.remove('d-none');
        errorDiv.textContent = message;
    }
});
