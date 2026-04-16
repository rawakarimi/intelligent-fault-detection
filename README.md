# Intelligent Fault Detection and Wear Monitoring System for Rotating Machinery

**Author:** Rawa Karimi  
**Institution:** Liverpool John Moores University  
**Module:** 6455ELE Engineering Project  
**Supervisor:** Dr. Princy Johnson  

---

## Project Overview

This repository contains the complete source code for an intelligent real-time fault detection system for a laboratory-scale DC motor. The system uses a five-sensor array connected to an ESP32-S3 microcontroller to acquire vibration, acoustic noise, temperature, current, and voltage data. A Random Forest classifier trained on 46 FFT and time-domain features achieves **99.67% test accuracy** across five fault conditions. A Mamdani fuzzy logic module produces a fault severity score from 0 to 100 and a plain-language maintenance recommendation. All components are integrated into a live Streamlit dashboard refreshing every one second.

---

## System Architecture

```
Sensor Array → ESP32-S3 → read_serial.py → sensor_log.csv
→ train_model_final.py → rf_model_fft.pkl
→ step3_dashboard_ml.py (live dashboard)
```

---

## Hardware Requirements

| Component | Purpose | Pin |
|---|---|---|
| ESP32-S3 Dev Module | Microcontroller | — |
| ADXL335 Accelerometer | Vibration (X, Y, Z) | GPIO 4, 5, 6 |
| MEMS Microphone | Acoustic noise | GPIO 7 |
| DS18B20 Temperature Sensor | Temperature | GPIO 1 (4.7kΩ pull-up) |
| INA219 Current/Voltage Monitor | Current & Voltage | SDA=GPIO 8, SCL=GPIO 9 |
| DC Motor | Test subject | External 12V PSU |

**Important:** Connect ESP32 GND, INA219 GND, and Power Supply GND together (common ground).

---

## Software Requirements

Install Python dependencies:

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn streamlit plotly joblib
```

---

## How to Run — Step by Step

### Step 1 — Flash ESP32 Firmware
1. Open `esp32_read/esp32_read.ino` in Arduino IDE
2. Install libraries: Adafruit INA219, DallasTemperature, OneWire
3. Select board: ESP32S3 Dev Module
4. Upload to ESP32

### Step 2 — Log Sensor Data
```bash
python read_serial.py
```
This opens the serial port and logs data to `sensor_log.csv`.  
Run for at least 5 minutes per fault condition.

### Step 3 — Train the Model
```bash
python train_model_final.py
```
This generates:
- `rf_model_fft.pkl` — trained Random Forest model
- `scaler_fft.pkl` — StandardScaler
- `feature_names.json` — feature column order

### Step 4 — Run the Live Dashboard
```bash
streamlit run step3_dashboard_ml.py
```
Open your browser at `http://localhost:8501`

---

## File Descriptions

| File | Description |
|---|---|
| `esp32_read/esp32_read.ino` | ESP32 firmware: RMS computation and CSV serial output |
| `read_serial.py` | Logs serial data from ESP32 to sensor_log.csv |
| `train_model_final.py` | Feature extraction, Random Forest training, model saving |
| `step2_fuzzy.py` | Mamdani fuzzy logic module: severity score and recommendations |
| `step3_dashboard_ml.py` | Live Streamlit dashboard integrating all components |
| `step1b_predict_fft.py` | Command-line prediction on latest sensor window |
| `feature_names.json` | Ordered list of 46 feature names used by the model |
| `figure4_2.py` | Generate Figure 4.2: raw acoustic noise time-series |
| `figure4_3.py` | Generate Figure 4.3: FFT spectrum vibration Healthy vs Full Fault |
| `figure4_4.py` | Generate Figure 4.4: FFT spectrum acoustic Healthy vs Full Fault |
| `figure4_5.py` | Generate Figure 4.5: confusion matrix heatmap |
| `figure4_6.py` | Generate Figure 4.6: feature importance bar chart |
| `figure4_7.py` | Generate Figure 4.7: fuzzy membership function plots |

---

## Results Summary

| Metric | Value |
|---|---|
| Test accuracy | 99.67% |
| 5-fold CV accuracy | 99.17% ± 0.38% |
| Total test windows | 2,102 |
| Misclassifications | 7 |
| Fuzzy severity range | 9.4 – 90.2 / 100 |
| Dataset size | 105,121 rows |

---

## Fault Conditions

| Label | Condition | Fuzzy Severity |
|---|---|---|
| 0 | Motor OFF | 9.4 / 100 |
| 1 | Healthy | 16.1 / 100 |
| 2 | Minor Fault | 22.5 / 100 |
| 3 | Major Fault | 68.1 / 100 |
| 4 | Full Fault | 90.2 / 100 |
