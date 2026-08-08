
document.getElementById('run-button').addEventListener('click', () => {
    const resultsDiv = document.getElementById('results');
    resultsDiv.innerHTML = 'Running analysis...';

    fetch('/run')
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => {
                    throw new Error(err.error || 'Unknown error occurred');
                });
            }
            return response.json();
        })
        .then(data => {
            resultsDiv.innerHTML = '';
            data.forEach(result => {
                const resultDiv = document.createElement('div');
                resultDiv.innerHTML = `
                    <h2>${result.module}</h2>
                    <p>Algorithm: ${result.algorithm}</p>
                    <p>Accuracy: ${result.accuracy}</p>
                    <p>F1 Score: ${result.f1_score}</p>
                `;
                resultsDiv.appendChild(resultDiv);
            });
        })
        .catch(error => {
            resultsDiv.innerHTML = `<div style="color: red;">Error: ${error.message}</div>`;
            console.error('Data processing failed:', error);
        });
});
