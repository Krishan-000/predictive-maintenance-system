# Predictive Maintenance System for Manufacturing Equipment

## Project Overview

This project is developed to predict machine failures using machine learning techniques. The system analyzes machine sensor data such as air temperature, process temperature, rotational speed, torque, and tool wear to determine whether a machine is likely to fail.

The main goal is to help industries perform maintenance before an actual breakdown occurs, reducing downtime and maintenance costs.

---

## Features

* Data preprocessing and cleaning
* Machine failure prediction using Random Forest
* Feature scaling and encoding
* Model evaluation and accuracy measurement
* Streamlit-based user interface
* Saved model for future predictions

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* Joblib
* Streamlit
* Matplotlib
* Seaborn

---

## Dataset

The project uses the AI4I Predictive Maintenance Dataset.

Dataset includes:

* Type
* Air Temperature
* Process Temperature
* Rotational Speed
* Torque
* Tool Wear
* Machine Failure

---

## Project Structure

PredictiveMaintenance/

├── data/

│   └── dataset.csv

├── models/

│   ├── model.pkl

│   └── scaler.pkl

├── source/

│   ├── preprocessing.py

│   ├── train.py

│   └── predict.py

├── streamlit.py

├── requirements.txt

└── README.md

---

## Installation

1. Clone the repository

```bash
git clone <repository-url>
```

2. Create a virtual environment

```bash
python -m venv venv
```

3. Activate the virtual environment

```bash
venv\Scripts\activate
```

4. Install required libraries

```bash
pip install -r requirements.txt
```

---

## Training the Model

Run the following command:

```bash
python src/train.py
```

The trained model and scaler will be saved inside the models folder.

---

## Running the Application

```bash
streamlit run app.py
```

After running the command, the application will open in your browser.

---

## Results

The Random Forest model achieved high prediction accuracy on the test dataset and can be used to identify possible machine failures based on sensor readings.

---

## Future Improvements

* Real-time sensor integration
* IoT device support
* Anomaly detection
* Remaining Useful Life (RUL) prediction
* Cloud deployment




