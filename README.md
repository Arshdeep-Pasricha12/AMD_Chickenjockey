# 🌟 ASL Neural Translator

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)](https://pytorch.org/)

**ASL Neural Translator** is a real-time American Sign Language (ASL) recognition system designed to bridge the communication gap between the Deaf and Hard of Hearing (DHH) community and the hearing world.

Developed under the **"AI for Social Good"** banner, the project acts as an assistive tool for inclusive communication, converting visual signs into text dialogue natively on edge devices without requiring cloud dependencies or expensive proprietary hardware (like smart gloves).

---

## 🚀 The Present MVP (What it does currently)

Our current implementation flawlessly translates isolated, continuous alphabet signs into cohesive text sentences.

We capture the user's hand movements via a standard laptop webcam using OpenCV. This video feed is processed asynchronously through Google's MediaPipe to extract **63 unique 3D coordinates (X, Y, Z)** of the hand's topology. This normalized vector array is then fed instantly into a customized, high-speed **PyTorch Neural Network (MLP)**.

### Key Current Features:

- **100% Offline Edge Processing:** The PyTorch model (`sign_model.pth`) runs entirely locally. It does not ping any cloud APIs, guaranteeing total privacy for sensitive conversations (e.g., at hospitals or banks) while ensuring true zero-latency feedback.
- **Smart Validation Buffering:** The system utilizes a rolling 15-frame confirmation buffer to eliminate misclassification jitter, ensuring a character is only printed once the model is highly confident.
- **Dynamic Text Aggregation:** It supports control gestures like `space` and `del` (backspace), allowing users to type entire paragraphs naturally and fluidly, rather than just isolated letters.
- **Modern UI:** Built on `CustomTkinter`, providing a distraction-free, high-contrast dark mode display suitable for public accessibility kiosks.

---

## 🔮 The Future Scope (Powered by AMD & Advanced AI)

While the current text-based MVP successfully validates the edge-intelligence concept, our future roadmap transforms the project into a comprehensive, multi-modal, two-way communicator heavily optimized for cutting-edge AMD architecture.

### 1. Integration of Text-To-Speech (TTS)

Currently, the system is a "Vision-to-Text" translator. In the future, we will integrate a localized neural TTS engine. As the user signs and the text sentence is assembled, the system will autonomously vocalize the sentence. This creates a completely hands-free, authentic "Voice" for the DHH user, allowing seamless conversation with individuals who only communicate audibly.

### 2. Transition from Characters to Continuous Action Models

The current Multi-Layer Perceptron (MLP) architecture is trained on static alphabet characters. To translate rapid, conversational ASL fluently, we will pivot to complex Recurrent Neural Networks (RNNs) or Transformer models capable of understanding temporal sequences (whole words and phrases based on motion vectors over time).

### 3. Native Hardware Optimization via AMD ROCm™

The massive computational requirements of real-time video transcription, spatial modeling (RNNs/Transformers), and audio synthesis (TTS) happening simultaneously on a single edge device cannot rely on standard CPUs alone.
Our future deployments will be built upon the **AMD ROCm™ open software ecosystem**.

- **Why AMD?** By leveraging AMD Radeon™ accelerators natively via ROCm, we can parallelize the heavy PyTorch inference pathways directly to the GPU. This eliminates API networking overhead while providing the massive teraflops necessary to run continuous multi-person gesture recognition and high-fidelity speech generation on standard commercial hardware (laptops and enterprise kiosks) without burning through battery or thermal limits.

---

## 🛠️ Technology Stack

- **Python:** Core programming logic linking the UI, vision, and AI modules.
- **PyTorch:** Advanced Deep Learning framework handling the Neural Network parameters, weights, and inference execution.
- **MediaPipe:** Highly accurate, topology-based 3D hand landmark tracking.
- **OpenCV:** Robust asynchronous webcam streaming and frame manipulation.
- **CustomTkinter:** Used to engineer an accessible, modern frontend GUI without web dependencies.
- **NumPy:** Dynamic loading of classification maps and intermediate data formatting.

---

## 💻 How to Run Locally

1. **Clone the repository:**

   ```bash
   git clone https://github.com/Arshdeep-Pasricha12/AMD_Chickenjockey.git
   cd AMD_Chickenjockey
   ```

2. **Install dependencies:**
   _(Ensure you have Python 3.9+ installed)_

   ```bash
   pip install opencv-python mediapipe numpy torch torchvision customtkinter pillow
   ```

3. **Run the application:**
   _(Make sure `sign_model.pth` and `classes.npy` are in the root folder!)_
   ```bash
   python app.py
   ```

---

_Built with ❤️ for a more inclusive world._
