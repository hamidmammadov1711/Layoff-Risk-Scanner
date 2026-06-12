# Layoff Risk Scanner

A professional, modular FastAPI web application for predicting employee layoff risk using a custom PyTorch Multi-Layer Perceptron (MLP) model.

The system features a hacker-themed, eye-friendly responsive terminal web interface where user inputs are dynamically converted to one-hot encoded vectors on the backend and evaluated by the neural network.

---

## 🚀 Key Features

- **FastAPI REST API**: Includes robust endpoints:
  - `GET /api/v1/schema`: Returns the metadata schema dynamically generating form fields.
  - `POST /api/v1/predict`: Performs high-speed inference on employee metrics.
- **Interactive Web Terminal**: Clean hacker-aesthetic UI rendering numeric range inputs and categorical drop-down selects.
- **Robust Preprocessing Pipeline**: Automatically maps 13 raw input metrics into the 46-dimensional one-hot encoded tensor expected by PyTorch.
- **Production Grade Architecture**: Structured Logging (JSONL), CORS middleware, SlowAPI rate-limiting, and dependency injection via Composition Root (`bootstrap.py`).
- **Comprehensive Unit Test Suite**: Verified using `pytest`.

---

## 🛠️ Installation & Setup

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system.

### 2. Create Virtual Environment
Create and activate a python virtual environment:
```powershell
# Create environment
python -m venv .venv

# Activate on Windows (PowerShell)
.venv\Scripts\Activate.ps1

# Activate on macOS/Linux
source .venv/bin/activate
```

### 3. Install Dependencies
Install all required python packages:
```bash
pip install -r requirements.txt
```

### 4. Setup Environment Variables
Copy the template configuration file and verify path settings:
```powershell
copy .env.example .env
```
Ensure that `MODEL_PATH` and `METADATA_PATH` in `.env` point to the correct files under the `model/` directory.

### 5. Generate Schema Metadata
Initialize the metadata schema from the raw dataset:
```bash
python generate_metadata.py
```
This parses the dataset, maps the categories, and writes the `model/metadata.json` contract file.

---

## 💻 Running the Application

### Start Development Server
Launch the FastAPI server using `uvicorn`:
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```
Open **[http://127.0.0.1:8000](http://127.0.0.1:8000)** in your browser to access the Workforce Impact Risk Analysis Terminal.

### Run Tests
Execute the automated test suite to ensure system integrity:
```bash
pytest
```

---

## ⚙️ Model Contract & Architecture

- **Raw Inputs**: 13 features (7 numerical, 6 categorical: `Education_Level`, `Industry`, `Job_Role`, `Company_Size`, `Job_Level`, `AI_Adoption_Level`).
- **Encoded Layer**: 46 dimensions (one-hot encoded values processed dynamically in `FeaturePreprocessor`).
- **Output**: 3 risk levels — `Low`, `Medium`, `High`.
- **Model Structure**: 3-layer MLP with BatchNorm and Dropout layers (`model/best_layoff_risk_model.pth`).

---

## 👤 Author & Contact

- **Author**: Hamid Mammadov
- **GitHub**: [hamidmammadov1711](https://github.com/hamidmammadov1711)
- **Email**: [info.hamidmammadov@gmail.com](mailto:info.hamidmammadov@gmail.com)

Feel free to reach out via email for questions, collaborations, or feedback regarding the demo!

---

## 📄 License

This project is licensed under a **modified MIT Demo License**. It is strictly intended for showcase, evaluation, and educational purposes. Production use or commercial exploitation is not permitted without prior written consent from the author. See the [LICENSE](file:///d:/PythonProject/AIMODEL/impact-jobs-layoff-risk/LICENSE) file for details.
