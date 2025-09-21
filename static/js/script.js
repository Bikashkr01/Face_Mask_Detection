// Configuration
const API_BASE_URL = 'http://localhost:5000';

// DOM Elements
const videoFeed = document.getElementById('video-feed');
const startBtn = document.getElementById('start-btn');
const stopBtn = document.getElementById('stop-btn');
const uploadBtn = document.getElementById('upload-btn');
const resetBtn = document.getElementById('reset-btn');
const fileInput = document.getElementById('file-input');
const videoWrapper = document.getElementById('video-wrapper');
const dropZone = document.getElementById('drop-zone');
const statusElement = document.getElementById('status');
const facesCountElement = document.getElementById('faces-count');
const withMaskElement = document.getElementById('with-mask');
const withoutMaskElement = document.getElementById('without-mask');
const accuracyElement = document.getElementById('accuracy');
const resultsList = document.getElementById('results-list');

// State variables
let isDetecting = false;
let stats = {
    totalFaces: 0,
    withMask: 0,
    withoutMask: 0
};
let statsUpdateInterval;

// Event Listeners
startBtn.addEventListener('click', startDetection);
stopBtn.addEventListener('click', stopDetection);
uploadBtn.addEventListener('click', () => fileInput.click());
resetBtn.addEventListener('click', resetStats);
fileInput.addEventListener('change', handleImageUpload);

// Drag and drop functionality
videoWrapper.addEventListener('dragover', handleDragOver);
videoWrapper.addEventListener('dragleave', handleDragLeave);
videoWrapper.addEventListener('drop', handleDrop);

// Initialize
checkBackendStatus();
videoWrapper.classList.add('no-image');

// Functions
async function checkBackendStatus() {
    try {
        const response = await fetch(`${API_BASE_URL}/status`);
        if (response.ok) {
            const data = await response.json();
            if (data.detecting) {
                isDetecting = true;
                videoFeed.src = `${API_BASE_URL}/video_feed`;
                statusElement.textContent = "Detecting...";
                updateUI();
            }
        }
    } catch (error) {
        console.error('Backend not responding:', error);
        statusElement.textContent = "Backend Not Connected";
    }
}

async function startDetection() {
    if (isDetecting) return;
    
    try {
        const response = await fetch(`${API_BASE_URL}/start`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        if (response.ok) {
            isDetecting = true;
            videoFeed.src = `${API_BASE_URL}/video_feed`;
            videoFeed.classList.remove('uploaded-image');
            videoWrapper.classList.remove('no-image');
            statusElement.textContent = "Detecting...";
            statusElement.className = "status-detecting";
            updateUI();
            
            // Start real-time stats updates
            startStatsUpdates();
        } else {
            throw new Error('Failed to start detection');
        }
    } catch (error) {
        console.error('Error starting detection:', error);
        statusElement.textContent = "Connection Error";
        statusElement.className = "status-error";
    }
}

async function stopDetection() {
    if (!isDetecting) return;
    
    try {
        const response = await fetch(`${API_BASE_URL}/stop`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        if (response.ok) {
            const data = await response.json();
            isDetecting = false;
            videoFeed.src = "";
            videoFeed.classList.remove('uploaded-image');
            videoWrapper.classList.add('no-image');
            statusElement.textContent = "Stopped";
            statusElement.className = "status-stopped";
            
            // Update final stats
            if (data.final_stats) {
                stats.totalFaces = data.final_stats.total_faces;
                stats.withMask = data.final_stats.with_mask;
                stats.withoutMask = data.final_stats.without_mask;
                updateStats();
            }
            
            // Stop stats updates
            stopStatsUpdates();
            updateUI();
        } else {
            throw new Error('Failed to stop detection');
        }
    } catch (error) {
        console.error('Error stopping detection:', error);
        statusElement.textContent = "Connection Error";
        statusElement.className = "status-error";
    }
}

function handleImageUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    
    // Validate file type
    const allowedTypes = ['image/jpeg', 'image/jpg', 'image/png', 'image/gif', 'image/bmp', 'image/webp'];
    if (!allowedTypes.includes(file.type)) {
        alert('Please select a valid image file (JPEG, PNG, GIF, BMP, or WebP)');
        fileInput.value = null;
        return;
    }
    
    // Validate file size (max 10MB)
    const maxSize = 10 * 1024 * 1024; // 10MB
    if (file.size > maxSize) {
        alert('File size too large. Please select an image smaller than 10MB.');
        fileInput.value = null;
        return;
    }
    
    statusElement.textContent = "Loading Image...";
    statusElement.className = "status-detecting";
    
    const reader = new FileReader();
    reader.onload = function(e) {
        try {
            // Display the uploaded image
            videoFeed.src = e.target.result;
            videoFeed.classList.add('uploaded-image');
            videoWrapper.classList.remove('no-image');
            
            // Send for processing
            processImage(e.target.result);
        } catch (error) {
            console.error('Error loading image:', error);
            statusElement.textContent = "Error loading image";
            statusElement.className = "status-error";
        }
    };
    
    reader.onerror = function() {
        console.error('Error reading file');
        statusElement.textContent = "Error reading file";
        statusElement.className = "status-error";
        fileInput.value = null;
    };
    
    reader.readAsDataURL(file);
}

async function processImage(imageData) {
    try {
        statusElement.textContent = "Analyzing Image...";
        statusElement.className = "status-detecting";
        
        const response = await fetch(`${API_BASE_URL}/detect`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
            },
            body: JSON.stringify({ image: imageData })
        });
        
        if (!response.ok) {
            const errorData = await response.json().catch(() => ({}));
            throw new Error(errorData.error || `Server error: ${response.status}`);
        }
        
        const data = await response.json();
        
        if (data.error) {
            throw new Error(data.error);
        }
        
        // Update stats
        stats.totalFaces += data.faces_detected;
        
        let withMaskCount = 0;
        data.results.forEach(result => {
            if (result.result === "MASK") {
                withMaskCount++;
            }
        });
        
        stats.withMask += withMaskCount;
        stats.withoutMask += (data.faces_detected - withMaskCount);
        
        // Update UI
        updateStats();
        
        // Display processed image
        if (data.processed_image) {
            videoFeed.src = data.processed_image;
            videoFeed.classList.add('uploaded-image');
            videoWrapper.classList.remove('no-image');
        }
        
        // Add to results list
        addDetectionResult(data.faces_detected, withMaskCount, data.faces_detected - withMaskCount);
        
        statusElement.textContent = "Analysis Complete";
        statusElement.className = "status-stopped";
        
    } catch (error) {
        console.error('Error processing image:', error);
        statusElement.textContent = `Error: ${error.message}`;
        statusElement.className = "status-error";
        
        // Show user-friendly error message
        setTimeout(() => {
            alert(`Failed to process image: ${error.message}`);
        }, 100);
    }
}

function updateStats() {
    facesCountElement.textContent = stats.totalFaces;
    withMaskElement.textContent = stats.withMask;
    withoutMaskElement.textContent = stats.withoutMask;
    
    if (stats.totalFaces > 0) {
        const accuracy = (stats.withMask / stats.totalFaces * 100).toFixed(1);
        accuracyElement.textContent = `${accuracy}%`;
    } else {
        accuracyElement.textContent = "0%";
    }
}

function addDetectionResult(faces, withMask, withoutMask) {
    // Clear empty message if it exists
    if (resultsList.querySelector('.empty-result')) {
        resultsList.innerHTML = '';
    }
    
    const timestamp = new Date().toLocaleTimeString();
    const resultItem = document.createElement('div');
    resultItem.className = `result-item ${withMask > withoutMask ? 'mask-detected' : 'no-mask-detected'}`;
    
    resultItem.innerHTML = `
        <span>${timestamp}</span>
        <span>Faces: ${faces}</span>
        <span>✅ ${withMask} | ❌ ${withoutMask}</span>
    `;
    
    // Add to top of list
    resultsList.insertBefore(resultItem, resultsList.firstChild);
    
    // Limit to 10 results
    if (resultsList.children.length > 10) {
        resultsList.removeChild(resultsList.lastChild);
    }
}

function startStatsUpdates() {
    statsUpdateInterval = setInterval(async () => {
        try {
            const response = await fetch(`${API_BASE_URL}/status`);
            if (response.ok) {
                const data = await response.json();
                if (data.stats) {
                    stats.totalFaces = data.stats.total_faces;
                    stats.withMask = data.stats.with_mask;
                    stats.withoutMask = data.stats.without_mask;
                    updateStats();
                }
            }
        } catch (error) {
            console.error('Error updating stats:', error);
        }
    }, 1000); // Update every second
}

function stopStatsUpdates() {
    if (statsUpdateInterval) {
        clearInterval(statsUpdateInterval);
        statsUpdateInterval = null;
    }
}

async function resetStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/reset_stats`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            }
        });
        
        if (response.ok) {
            stats.totalFaces = 0;
            stats.withMask = 0;
            stats.withoutMask = 0;
            updateStats();
            
            // Clear results list
            resultsList.innerHTML = '<div class="empty-result">No detections yet</div>';
        }
    } catch (error) {
        console.error('Error resetting stats:', error);
    }
}

// Drag and drop handlers
function handleDragOver(e) {
    e.preventDefault();
    dropZone.classList.add('drag-over');
}

function handleDragLeave(e) {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
}

function handleDrop(e) {
    e.preventDefault();
    dropZone.classList.remove('drag-over');
    
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        const file = files[0];
        // Create a fake event object for handleImageUpload
        const fakeEvent = {
            target: {
                files: [file]
            }
        };
        handleImageUpload(fakeEvent);
    }
}

function updateUI() {
    startBtn.disabled = isDetecting;
    stopBtn.disabled = !isDetecting;
    
    if (isDetecting) {
        startBtn.classList.add('disabled');
        stopBtn.classList.remove('disabled');
    } else {
        startBtn.classList.remove('disabled');
        stopBtn.classList.add('disabled');
    }
}