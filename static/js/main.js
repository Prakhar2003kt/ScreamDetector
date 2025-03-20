document.addEventListener('DOMContentLoaded', function() {
    const form = document.getElementById('uploadForm');
    const results = document.getElementById('results');
    const resultAlert = document.getElementById('resultAlert');
    const resultText = document.getElementById('resultText');
    const confidenceText = document.getElementById('confidenceText');
    const errorDiv = document.getElementById('error');
    const analyzeBtn = document.getElementById('analyzeBtn');
    const loading = document.getElementById('loading');

    form.addEventListener('submit', async function(e) {
        e.preventDefault();

        const fileInput = document.getElementById('audioFile');
        const file = fileInput.files[0];

        if (!file) {
            showError('Please select an audio file');
            return;
        }

        // Hide previous results/errors
        results.classList.add('d-none');
        errorDiv.classList.add('d-none');

        // Show loading state
        loading.classList.remove('d-none');
        analyzeBtn.disabled = true;

        const formData = new FormData();
        formData.append('audio', file);

        try {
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
            loading.classList.add('d-none');
            analyzeBtn.disabled = false;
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
        loading.classList.add('d-none');
        errorDiv.classList.remove('d-none');
        errorDiv.textContent = message;
    }
});