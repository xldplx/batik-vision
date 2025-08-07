import io
import json
import numpy as np
import tensorflow as tf
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, Response
from PIL import Image

# set up the main web app using fastapi.
app = FastAPI()

# paths to our model and class names file.
MODEL_PATH = 'batik_classifier_model.keras'
CLASS_NAMES_PATH = 'class_names.json'

model = None
class_names = None

@app.on_event("startup")
def load_stuff():
    # this function runs once when the server starts.
    # it loads the model into memory so we don't have to load it for every prediction.
    global model, class_names
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        with open(CLASS_NAMES_PATH, 'r') as f:
            class_names = json.load(f)
        print("--> model and class names loaded.")
    except Exception as e:
        print(f"--> error loading files: {e}")

def process_image(image_bytes: bytes):
    # takes an uploaded image and gets it ready for the model.
    try:
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        # our model was trained on 128x128 images, so we resize the upload to match.
        image = image.resize((128, 128))
        image_array = np.array(image)
        # the model expects a "batch" of images, so we add an extra dimension.
        image_array = np.expand_dims(image_array, axis=0)
        return image_array
    except Exception:
        raise HTTPException(status_code=400, detail="invalid image file.")

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # this is the main prediction endpoint. the frontend sends images here.
    if not model:
        raise HTTPException(status_code=500, detail="model isn't loaded.")
    
    image_bytes = await file.read()
    
    # get the image ready for the model.
    processed_image = process_image(image_bytes)
    
    # the actual prediction step.
    prediction = model.predict(processed_image)
    
    # the prediction is an array of probabilities. we find the highest one.
    predicted_index = np.argmax(prediction[0])
    confidence = float(np.max(prediction[0]))
    label = class_names[predicted_index]
    
    return {"predicted_class": label, "confidence": confidence}

@app.get("/favicon.ico", include_in_schema=False)
async def favicon():
    # handle browser's request for a favicon to prevent 404 errors in logs.
    return Response(status_code=204)

@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    # this endpoint serves the main html page for our app.
    html_content = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>BatikVision</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=JetBrains+Mono:ital,wght@0,400;0,700;1,400&display=swap" rel="stylesheet">
        <style>
            body { font-family: 'JetBrains Mono', monospace; background-color: #f8f9fa; }
            .drop-zone {
                border: 2px dashed #dee2e6;
                transition: background-color 0.2s ease-in-out, border-color 0.2s ease-in-out;
            }
            .drop-zone--over {
                border-color: #495057;
                background-color: #e9ecef;
            }
            .loader {
                border: 3px solid #e9ecef;
                border-top: 3px solid #343a40;
                border-radius: 50%;
                width: 30px;
                height: 30px;
                animation: spin 1s linear infinite;
            }
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        </style>
    </head>
    <body class="text-gray-800 flex flex-col items-center justify-center min-h-screen p-4">

        <div class="w-full max-w-lg">
            <header class="text-center mb-6">
                <h1 class="text-2xl font-bold text-gray-900">BatikVision</h1>
                <p class="text-gray-600 text-sm mt-1">ai-powered batik pattern classifier</p>
            </header>

            <main class="bg-white rounded-lg shadow-sm p-6">
                <div id="upload-container">
                    <div id="drop-zone" class="drop-zone w-full rounded-lg p-10 text-center cursor-pointer">
                        <input type="file" id="file-input" class="hidden" accept="image/*">
                        <div class="flex flex-col items-center text-gray-500">
                             <svg class="w-8 h-8 mb-3" fill="none" stroke="currentColor" viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M4 16v1a3 3 0 003 3h10a3 3 0 003-3v-1m-4-8l-4-4m0 0L8 8m4-4v12"></path></svg>
                            <p class="font-semibold">drag & drop or <span class="text-gray-800 underline">click to browse</span></p>
                        </div>
                    </div>
                </div>

                <div id="result-container" class="hidden text-center">
                    <div class="flex justify-center items-center mb-4">
                        <img id="preview-image" class="rounded-md max-h-60 shadow-sm border" alt="Uploaded Batik">
                    </div>
                    <div id="loader" class="loader mx-auto"></div>
                    <div id="prediction-result" class="hidden">
                         <h2 id="predicted-class" class="text-2xl font-bold text-gray-900"></h2>
                         <p class="text-sm text-gray-600 mt-1">confidence: <span id="confidence-score" class="font-medium"></span></p>
                    </div>
                     <div id="error-message" class="hidden p-3 bg-red-50 text-red-600 text-sm rounded-lg"></div>
                    <button id="reset-button" class="mt-4 text-gray-500 hover:text-gray-800 text-sm underline transition">try another image</button>
                </div>
            </main>
        </div>

        <footer class="text-center mt-6 text-gray-500 text-xs">
            <p>a project by <a href="https://github.com/xldplx" target="_blank" class="underline hover:text-gray-800">xldplx</a>. built with fastapi & tensorflow.</p>
        </footer>

        <script>
            // make sure the script runs after the whole page is loaded
            document.addEventListener('DOMContentLoaded', () => {
                const dropZone = document.getElementById('drop-zone');
                const fileInput = document.getElementById('file-input');
                const uploadContainer = document.getElementById('upload-container');
                const resultContainer = document.getElementById('result-container');
                const previewImage = document.getElementById('preview-image');
                const loader = document.getElementById('loader');
                const predictionResult = document.getElementById('prediction-result');
                const predictedClass = document.getElementById('predicted-class');
                const confidenceScore = document.getElementById('confidence-score');
                const errorMessage = document.getElementById('error-message');
                const resetButton = document.getElementById('reset-button');

                // --- event listeners ---
                dropZone.addEventListener('click', () => fileInput.click());
                fileInput.addEventListener('change', () => {
                    if (fileInput.files.length > 0) {
                        handleFile(fileInput.files[0]);
                    }
                });

                dropZone.addEventListener('dragover', (e) => {
                    e.preventDefault();
                    dropZone.classList.add('drop-zone--over');
                });
                ['dragleave', 'dragend'].forEach(type => {
                    dropZone.addEventListener(type, () => {
                        dropZone.classList.remove('drop-zone--over');
                    });
                });
                dropZone.addEventListener('drop', (e) => {
                    e.preventDefault();
                    dropZone.classList.remove('drop-zone--over');
                    if (e.dataTransfer.files.length > 0) {
                        fileInput.files = e.dataTransfer.files;
                        handleFile(e.dataTransfer.files[0]);
                    }
                });

                resetButton.addEventListener('click', () => {
                    uploadContainer.classList.remove('hidden');
                    resultContainer.classList.add('hidden');
                    predictionResult.classList.add('hidden');
                    errorMessage.classList.add('hidden');
                    fileInput.value = '';
                });

                // --- core functions ---
                function handleFile(file) {
                    uploadContainer.classList.add('hidden');
                    resultContainer.classList.remove('hidden');
                    previewImage.src = URL.createObjectURL(file);
                    
                    loader.classList.remove('hidden');
                    predictionResult.classList.add('hidden');
                    errorMessage.classList.add('hidden');

                    const formData = new FormData();
                    formData.append('file', file);

                    fetch('/predict', {
                        method: 'POST',
                        body: formData
                    })
                    .then(response => {
                        if (!response.ok) {
                            return response.json().then(err => { throw new Error(err.detail || 'an unknown error occurred') });
                        }
                        return response.json();
                    })
                    .then(data => {
                        displayPrediction(data);
                    })
                    .catch(error => {
                        displayError(error.message);
                    });
                }

                function displayPrediction(data) {
                    loader.classList.add('hidden');
                    predictedClass.textContent = data.predicted_class;
                    confidenceScore.textContent = `${(data.confidence * 100).toFixed(1)}%`;
                    predictionResult.classList.remove('hidden');
                }

                function displayError(message) {
                    loader.classList.add('hidden');
                    errorMessage.textContent = `error: ${message}`;
                    errorMessage.classList.remove('hidden');
                }
            });
        </script>
    </body>
    </html>
    """
    return HTMLResponse(content=html_content)
