# Research Paper Comparison

## 1. Introduction

This document presents a comparative study of four research papers related to driver drowsiness detection. The objective is to understand the algorithms, techniques, hardware and tools used in existing systems and identify suitable approaches for our project.

## 2. Comparison of Research Papers

### Paper 1: Magán et al. (2022) – Applied Sciences

- **Techniques:** EfficientNetB0, GRU, CNN, Support Vector Machine (SVM), Eye Aspect Ratio (EAR) and fuzzy inference system.
- **Face detection:** HOG and facial landmarks using dlib.
- **Dataset:** UTA-RLDD and YawDD.
- **Main features:** Eye closure, blinking, microsleep detection and yawning.
- **Key observation:** The paper explores both deep learning and facial-feature-based approaches for detecting drowsiness.

### Paper 2: Siddiqui et al. (2021) – Sensors

- **Algorithms:** Support Vector Machine (SVM), Decision Tree, Logistic Regression, Gradient Boosting, Extra Trees and Multi-Layer Perceptron (MLP).
- **Technology:** IR-UWB radar.
- **Main features:** Respiration-rate estimation using signal processing and machine learning.
- **Dataset:** Data collected from 40 professional male drivers.
- **Key observation:** This approach uses physiological signals rather than facial expressions and requires specialised radar hardware.

### Paper 3: Florez et al. (2024) – Sensors

- **Algorithms:** Custom CNN (DD-AI), InceptionV3, VGG16 and ResNet50V2.
- **Tools:** Python and MediaPipe Face Mesh.
- **Main features:** Eye-state classification, yawning detection using Mouth Aspect Ratio (MAR), and visual explanations using Grad-CAM.
- **Dataset:** NITYMED.
- **Key observation:** This paper provides a camera-based deep learning approach that can be adapted for a laptop webcam application.

### Paper 4: Bajaj et al. (2023) – Sensors

- **Techniques:** MTCNN, Support Vector Machine (SVM), PERCLOS and physiological signal analysis.
- **Hardware:** Raspberry Pi, Pi Camera and GSR sensor.
- **Dataset:** NTHU-DDD and an additional simulator-based test.
- **Main features:** Facial behaviour and skin conductance monitoring.
- **Key observation:** The paper combines behavioural and physiological information to identify driver drowsiness.

## 3. Commonly Used Techniques

The following techniques appear across the reviewed research:

- **CNN:** Used for image-based eye-state and drowsiness classification.
- **SVM:** Used as a machine learning classification technique.
- **Facial Landmark Detection:** Helps identify facial regions and measure eye or mouth movements.
- **EAR:** Used to estimate eye closure and blinking.
- **PERCLOS:** Measures the proportion of time the eyes remain closed.
- **MAR:** Used to analyse mouth opening and detect yawning.

## 4. Proposed Approaches for Our Project

Based on the research comparison, our project will implement two camera-based approaches:

**Approach 1: Traditional Computer Vision**
- MediaPipe facial landmark detection.
- Eye Aspect Ratio (EAR).
- Blink and prolonged eye-closure detection.
- PERCLOS-based drowsiness estimation.

**Approach 2: Deep Learning**
- Eye-region extraction and preprocessing.
- CNN-based eye-state classification.
- Training and testing using a suitable labelled dataset.
- Temporal analysis of eye-state predictions.

Additional features such as yawning detection, head movement monitoring, audio alerts and a graphical dashboard will be integrated into the application.

## 5. Comparative Evaluation

Both approaches will be evaluated using suitable test data and the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Processing Speed (FPS)

The results will be used to compare the performance of the two approaches.

## 6. Conclusion

The research papers demonstrate different approaches to driver drowsiness detection, including computer vision, deep learning, machine learning and physiological monitoring. Based on feasibility and the availability of laptop webcam hardware, our project will focus on comparing an EAR-based computer vision approach with a CNN-based eye-state classification approach. This comparison will help us understand their performance, advantages and limitations.
