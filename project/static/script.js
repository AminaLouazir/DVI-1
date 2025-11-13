document.getElementById('searchForm').addEventListener('submit', async (e) => {
    e.preventDefault();
    
    const formData = new FormData(e.target);
    const mode = formData.get('mode');
    const metric = formData.get('metric');
    
    // Show loading
    document.getElementById('loading').style.display = 'block';
    document.getElementById('resultsSection').style.display = 'none';
    
    try {
        const response = await fetch('/', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.error) {
            alert('Error: ' + data.error);
            return;
        }
        
        displayResults(data);
    } catch (error) {
        alert('Error: ' + error.message);
    } finally {
        document.getElementById('loading').style.display = 'none';
    }
});

function displayResults(data) {
    const resultsSection = document.getElementById('resultsSection');
    const resultsTitle = document.getElementById('resultsTitle');
    const queryImageDiv = document.getElementById('queryImage');
    const resultsGrid = document.getElementById('resultsGrid');
    
    // Update title based on mode
    const modeEmoji = data.mode === 'formes' ? '📐' : '🎨';
    const modeText = data.mode === 'formes' ? 'Shape-based' : 'Texture-based';
    const metricText = data.metric.charAt(0).toUpperCase() + data.metric.slice(1);
    resultsTitle.textContent = `${modeEmoji} ${modeText} Results (${metricText} Distance)`;
    
    // Display query image
    queryImageDiv.innerHTML = `
        <div class="query-image-container">
            <h3>Query Image</h3>
            <img src="${data.query_image}" alt="Query Image">
        </div>
    `;
    
    // Display results
    resultsGrid.innerHTML = '';
    data.results.forEach((result, index) => {
        const similarity = (1 / (1 + result.dist) * 100).toFixed(1);
        
        const resultCard = document.createElement('div');
        resultCard.className = 'result-card';
        resultCard.innerHTML = `
            <div class="result-rank">#${index + 1}</div>
            <img src="${result.img_url}" alt="${result.fname}">
            <div class="result-info">
                <div class="result-name">${result.fname}</div>
                <div class="result-distance">Distance: ${result.dist.toFixed(4)}</div>
                <div class="result-similarity">Similarity: ${similarity}%</div>
            </div>
        `;
        resultsGrid.appendChild(resultCard);
    });
    
    resultsSection.style.display = 'block';
}