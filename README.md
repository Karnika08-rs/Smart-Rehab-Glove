# 🧤 Smart Rehab Glove
### AI-Assisted Hand Rehabilitation and Movement Classification System

<p align="center">
  <b>Artificial Intelligence | Biomedical Engineering | Machine Learning | Healthcare Technology</b>
</p>

---

## 📌 Project Overview

The **Smart Rehab Glove** is an academic project that explores the integration of Artificial Intelligence, machine learning and wearable sensor technology for hand rehabilitation monitoring.

The system aims to classify hand rehabilitation exercises using image-based machine learning techniques, with the potential for integration with wearable sensors to monitor hand movements.

This project investigates how AI-assisted technologies can contribute to rehabilitation engineering and assistive healthcare applications.

## 🎯 Objectives

- Develop a prototype for monitoring hand rehabilitation exercises.
- Explore machine learning techniques for hand movement classification.
- Investigate image-based classification of rehabilitation activities.
- Explore wearable sensor integration for movement monitoring.
- Evaluate the performance of machine learning models.

## 🏗️ System Architecture

The project follows an image-based machine learning workflow:

1. Image dataset collection.
2. Image preprocessing and labelling.
3. Dataset splitting into training, validation and testing sets.
4. Model training using ResNet18.
5. Model evaluation.
6. Hand rehabilitation exercise classification.

**Architecture:**

```text
Rehabilitation Exercise Images
             |
             v
      Image Preprocessing
             |
             v
       Label Processing
             |
             v
       Dataset Splitting
             |
             v
       ResNet18 Model
             |
             v
     Model Evaluation
             |
             v
  Hand Movement Classification
```

## 🖐️ Rehabilitation Exercise Categories

The dataset contains five rehabilitation exercise categories:

| No. | Exercise Category |
|---|---|
| 1 | Large Diameter |
| 2 | Palmar Pinch |
| 3 | Parallel Extension |
| 4 | Precision Disk |
| 5 | Precision Sphere |

## 🧠 Machine Learning Approach

**Model:** ResNet18

ResNet18 is a convolutional neural network architecture used for image classification.

The model was explored to classify images belonging to different hand rehabilitation exercise categories.

### Model Development Workflow

- Image preprocessing.
- Dataset labelling.
- Training and validation.
- Model optimisation.
- Testing on unseen images.
- Performance evaluation.

## 📊 Dataset Information

The image dataset contains:

- Total images: 3,540
- Number of classes: 5
- Training images: 2,476
- Validation images: 356
- Testing images: 708

The dataset was divided into separate training, validation and testing sets to evaluate model generalisation.

Dataset files and sample images should be included only where sharing is permitted.

## 📈 Model Performance

The project includes experiments using ResNet18.

**Fresh dataset split experiment:**

- Test accuracy: 71.75%

Additional evaluation metrics to be documented:

- Precision
- Recall
- Macro F1-score
- Confusion matrix

Performance values should be associated with their corresponding experiment and model checkpoint.

## 🔧 Hardware Components

The planned hardware prototype includes:

- Raspberry Pi Pico
- Flex sensors
- IMU sensor
- Force sensor
- Supporting electronic components

The hardware component list represents the prototype setup and planned integration. The sensor-based system should not be described as fully integrated unless demonstrated.

## 💻 Software and Technologies

| Technology | Purpose |
|---|---|
| Python | Programming |
| PyTorch | Deep learning |
| Torchvision | Image processing and models |
| NumPy | Numerical operations |
| Pandas | Dataset management |
| Matplotlib | Visualisation |
| Scikit-learn | Model evaluation |
| GitHub | Version control |

## 📁 Repository Structure

```text
Smart-Rehab-Glove/
│
├── README.md
├── requirements.txt
│
├── dataset/
│   └── dataset_information.md
│
├── src/
│   ├── preprocessing/
│   ├── training/
│   └── prediction/
│
├── results/
│   ├── confusion_matrix.png
│   └── evaluation_report.md
│
├── hardware/
│   └── hardware_information.md
│
└── project_images/
    └── prototype.jpg
```

*The structure above is the recommended organisation. Update it to match the actual repository folders.*

## 🚀 Future Improvements

- Improve classification performance and generalisation.
- Explore sensor-based hand movement recognition.
- Investigate sensor fusion techniques.
- Develop real-time movement monitoring.
- Explore lightweight models for embedded systems.
- Conduct further validation with appropriate research supervision.

## 🔬 Research Significance

This project provides an opportunity to explore the intersection of:

- Artificial Intelligence
- Rehabilitation Engineering
- Biomedical Sensors
- Computer Vision
- Assistive Healthcare Technology

It also provides a foundation for further research into intelligent rehabilitation monitoring systems.

## 👩‍💻 Project Author

**Karnika R S**

B.Tech – Artificial Intelligence and Data Science (Medical Engineering)

Amrita Vishwa Vidyapeetham, Coimbatore

## 📌 Project Status

Academic prototype and machine learning experimentation.

## ⚠️ Disclaimer

This project is developed for academic and research-learning purposes. It is not a clinically validated medical device and should not be used to make medical decisions.

## 📜 License

This project is licensed under the MIT License, subject to the terms of the repository's LICENSE file.
