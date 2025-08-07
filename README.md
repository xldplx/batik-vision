# batik-vision

currently in progress, stay tuned for more.

## requirements

this project requires python 3.9+ and the dependencies listed in `requirements.txt`.

you will also need a kaggle account and an api token (`kaggle.json`) to download the dataset for training.

## how to run

1.  **clone the repository:**
    ```bash
    git clone [https://github.com/xldplx/batik-vision.git](https://github.com/xldplx/batik-vision.git)
    cd batik-vision
    ```

2.  **set up a virtual environment:**
    ```bash
    python -m venv venv
    .\venv\Scripts\activate
    ```

3.  **install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

4.  **run the model training script (only needs to be done once):**
    ```bash
    python train_model.py
    ```

5.  **run the web application:**
    ```bash
    uvicorn main:app --reload
    ```

6.  open your browser and go to `http://127.0.0.1:8000`.
