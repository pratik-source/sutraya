# 🧠 SUTRAYA

> **AI Research, Development & Experimentation Log**
> Building an intelligent personal knowledge platform — from handwritten documents to searchable, understandable digital knowledge.

<p align="center">
  <img src="https://img.shields.io/badge/Project-Active%20Development-2563EB?style=for-the-badge" alt="Project status: active development">
  <img src="https://img.shields.io/badge/Domain-AI%20%26%20Machine%20Learning-7C3AED?style=for-the-badge" alt="Domain: AI and Machine Learning">
  <img src="https://img.shields.io/badge/Current%20Focus-SHIE-0F766E?style=for-the-badge" alt="Current focus: SHIE">
  <img src="https://img.shields.io/badge/Documentation-v1.0-475569?style=for-the-badge" alt="Documentation version 1.0">
</p>

| Project information                 | Details                                      |
| ----------------------------------- | -------------------------------------------- |
| **Domain**                    | Artificial Intelligence and Machine Learning |
| **Current development phase** | SHIE — Handwriting Intelligence Engine      |
| **Documentation version**     | 1.0                                          |
| **Documentation date**        | 6 December 2026                              |
| **Project status**            | Active development                           |

---

## 📚 Table of Contents

1. [Project Introduction](#project-introduction)
2. [Project Vision and Objectives](#project-vision-and-objectives)
3. [Project Ideation and Topic Selection](#project-ideation-and-topic-selection)
4. [SUTRAYA Product Scope](#sutraya-product-scope)
5. [Research and Development Strategy](#research-and-development-strategy)
6. [Development Environment](#development-environment)
7. [Project Architecture and Folder Organization](#project-architecture-and-folder-organization)
8. [SHIE – SUTRAYA Handwriting Intelligence Engine](#shie--sutraya-handwriting-intelligence-engine)
9. [Dataset Preparation and Documentation](#dataset-preparation-and-documentation)
10. [SHIE Model Architecture](#shie-model-architecture)
11. [Training Pipeline Development](#training-pipeline-development)
12. [CTC Feasibility and Technical Audits](#ctc-feasibility-and-technical-audits)
13. [Model Training and Checkpoint History](#model-training-and-checkpoint-history)
14. [Validation Evaluation and Performance Profiling](#validation-evaluation-and-performance-profiling)
15. [Character-Level Error Analysis](#character-level-error-analysis)
16. [Forced Alignment Analysis](#forced-alignment-analysis)
17. [Character Crop Analysis](#character-crop-analysis)
18. [Image Preprocessing Experiments](#image-preprocessing-experiments)
19. [Quantitative CLAHE Experiment](#quantitative-clahe-experiment)
20. [Experimental Findings and Technical Decisions](#experimental-findings-and-technical-decisions)
21. [Current Project Status](#current-project-status)
22. [Pending Work and Future Research](#pending-work-and-future-research)
23. [Experiment Documentation Protocol](#experiment-documentation-protocol)
24. [Important Research Notes](#important-research-notes)
25. [Final Development Summary](#final-development-summary)

---

## 1. Project Introduction

---

SUTRAYA is an AI-powered personal knowledge management platform designed to convert physical handwritten and printed information into structured, searchable, editable and intelligent digital knowledge.

The central idea behind SUTRAYA is to make information stored in notebooks, books and scanned documents accessible through artificial intelligence.

Traditional document scanning applications primarily convert physical documents into digital images or PDFs. However, scanned documents often remain difficult to search, edit, understand and interact with.

SUTRAYA aims to overcome these limitations by combining handwriting recognition, document understanding, language models, information retrieval and intelligent question-answering capabilities.

The project is being developed with a research-oriented approach. Instead of relying entirely on existing OCR services, we intend to develop and train our own AI models for important components.

The first major AI subsystem being developed is SHIE.

### 1.1 Core Problem Statement

A significant amount of valuable information exists in handwritten notebooks and physical documents.

However, extracting information from these documents presents several challenges:

Human handwriting varies significantly between individuals.

Some handwriting is difficult even for humans to read.

Traditional OCR systems struggle with connected and irregular handwritten characters.

Scanned documents are often not searchable.

Information distributed across multiple documents is difficult to retrieve.

Existing scanning workflows do not provide complete document understanding.

SUTRAYA aims to develop an intelligent system that can recognize, organize, retrieve and understand information from these documents.

### 1.2 Main Research Direction

The project focuses on developing an integrated AI platform rather than a single OCR application.

The initial research priority is to build a reliable handwriting recognition engine, followed by document understanding and intelligent knowledge retrieval.

## 2. Project Vision and Objectives

---

### 2.1 Vision

To develop an intelligent personal knowledge platform that can understand information from handwritten notebooks, printed documents and digital PDFs.

### 2.2 Primary Objectives

Recognize handwritten English text, including difficult handwriting.

Recognize printed text from scanned documents.

Convert handwritten notebooks into digital documents.

Generate searchable and editable PDFs.

Support interaction with uploaded or scanned documents.

Enable users to ask questions about their documents.

Search across all stored documents.

Preserve useful context from previous problem-solving sessions.

Solve mathematical and other academic questions.

Understand document elements such as tables, equations, flowcharts and diagrams.

Provide text-to-speech functionality for reading documents.

Support editing and correction of extracted document content.

### 2.3 Long-Term Product Direction

The long-term goal is to build SUTRAYA as a mobile-first AI platform.

A user should be able to capture a notebook page using a mobile camera, allow SUTRAYA to recognize the handwriting, convert it into a structured digital document and then interact with that information using AI.

## 3. Project Ideation and Topic Selection

---

### 3.1 Initial Idea Exploration

During the initial project planning stage, multiple AI-based product concepts were considered.

One early concept was MEDINTEL AI, a medical-image-focused multi-hospital SaaS platform.

The concept was later rejected because the project direction was reconsidered.

The focus shifted toward a broader personal knowledge platform that could solve practical problems involving handwritten documents, scanned books and information retrieval.

### 3.2 Final Project Selection

After exploring different naming possibilities, the project name SUTRAYA was selected.

The final direction became an AI-powered document intelligence and personal knowledge platform.

### 3.3 Why This Direction Was Selected

The selected concept offers opportunities to explore multiple important areas of AI and software engineering:

Handwritten Text Recognition (HTR)

Optical Character Recognition (OCR)

Deep Learning

Computer Vision

Natural Language Processing

Language Models

Information Retrieval

Document Understanding

Multimodal AI

The project also provides opportunities for future product development beyond the academic submission.

## 4. SUTRAYA Product Scope

---

The planned platform contains several major capabilities.

| Capability              | Description                                        |
| ----------------------- | -------------------------------------------------- |
| Notebook Scanner        | Capture notebook pages using a mobile camera       |
| Handwriting Recognition | Convert handwriting into digital text              |
| Printed OCR             | Extract printed text                               |
| PDF Generation          | Create searchable and editable documents           |
| Document Chat           | Ask questions about uploaded documents             |
| Global Search           | Search information across stored PDFs              |
| Contextual Memory       | Preserve relevant previous problem-solving context |
| Mathematical Solving    | Understand and solve mathematical questions        |
| Diagram Understanding   | Interpret flowcharts and diagrams                  |
| Table Understanding     | Extract and understand tabular information         |
| Equation Recognition    | Understand mathematical expressions                |
| Text-to-Speech          | Read documents aloud                               |
| Document Editing        | Correct and modify recognized document content     |

These are planned product capabilities. They are not all implemented yet.

## 5. Research and Development Strategy

---

SUTRAYA follows a custom research and development approach.

The strategy is to develop important AI components independently, evaluate them using measurable metrics and gradually integrate them into the complete platform.

### 5.1 Development Philosophy

We follow these principles:

Understand the underlying algorithms before implementation.

Build individual components and validate them independently.

Maintain reproducible experiments.

Use appropriate datasets for training and evaluation.

Measure performance using established metrics.

Analyze errors instead of relying only on aggregate accuracy.

Avoid changing working components without experimental justification.

Preserve the results of failed experiments.

Keep the test dataset independent from development decisions.

### 5.2 Current Development Priority

The first major development target is SHIE, the handwriting recognition subsystem.

The objective is to establish a reliable handwriting recognition foundation before expanding into other AI components.

## 6. Development Environment

---

The following environment was used during the SHIE development stage.

### 6.1 Hardware

| Component                          | Configuration           |
| ---------------------------------- | ----------------------- |
| GPU                                | NVIDIA GeForce GTX 1650 |
| GPU Memory                         | 4 GB                    |
| System RAM                         | 8 GB                    |
| GPU Driver                         | 592.82                  |
| `CUDA` reported by NVIDIA driver | 13.1                    |
| Development Platform               | Windows                 |

### 6.2 Software

| Component               | Configuration            |
| ----------------------- | ------------------------ |
| Operating System        | Windows                  |
| Python                  | 3.13.5                   |
| Virtual Environment     | `.venv`                |
| Deep Learning Framework | PyTorch                  |
| Computer Vision         | OpenCV                   |
| Dataset                 | IAM Handwriting Database |
| Development Interface   | VS Code / PowerShell     |

The project environment was configured to use GPU acceleration.

The installed PyTorch environment was verified through `CUDA` availability and successful model operations.

The recorded PyTorch installation command used:

`torch==2.14.1 torchvision==0.29.1`

with the PyTorch `CUDA` 12.6 package index.

The installed environment passed `pip check`.

> **Note:** Preserve the actual output of `pip freeze` in the development environment record to maintain an exact dependency snapshot.

### 6.3 Project Root

The working project directory is:

C:\Users\HP\OneDrive\Desktop\Project - S\SUTRAYA

## 7. Project Architecture and Folder Organization

---

The project uses a modular structure.

The SHIE implementation is maintained under:

`src/shie/`

The IAM dataset is stored under:

`datasets/iam/`

The SHIE vocabulary configuration is stored at:

`configs/shie_vocabulary.json`

The model checkpoint directory is:

`checkpoints/shie/`

Experimental outputs are maintained under:

`experiments/shie/`

Important known files and directories include:

| Path                                     | Purpose                    |
| ---------------------------------------- | -------------------------- |
| `src/shie/`                            | SHIE implementation        |
| `src/preprocessing/export_iam.py`      | IAM dataset export         |
| `datasets/iam/`                        | IAM dataset files          |
| `configs/shie_vocabulary.json`         | Character vocabulary       |
| `checkpoints/shie/best_model.pth`      | Best recorded checkpoint   |
| `checkpoints/shie/last_checkpoint.pth` | Latest training checkpoint |
| `experiments/shie/`                    | Experimental outputs       |

The complete project directory listing was previously captured in tree.txt.

That listing should be treated as the authoritative folder-structure reference.

## 8. SHIE – SUTRAYA Handwriting Intelligence Engine

---

### 8.1 Introduction

SHIE stands for SUTRAYA Handwriting Intelligence Engine.

It is the handwriting recognition subsystem responsible for converting handwritten image content into machine-readable text.

The initial implementation focuses on handwritten English line recognition using the IAM Handwriting Database.

### 8.2 Why We Need a Custom Handwriting Recognition Engine

Traditional OCR systems are often optimized for printed text.

Handwriting introduces additional challenges:

Different writing styles.

Connected characters.

Irregular character spacing.

Variable word spacing.

Slanted text.

Different character sizes.

Inconsistent stroke thickness.

Ambiguous character shapes.

A custom handwriting recognition model gives us control over the architecture, preprocessing, training strategy and optimization process.

### 8.3 Initial Recognition Scope

The current SHIE implementation focuses on:

English handwritten text.

Line-level image recognition.

Character sequence prediction.

`CTC`-based decoding.

It is not yet a complete page-layout understanding or multilingual handwriting system.

## 9. Dataset Preparation and Documentation

---

### 9.1 Dataset Selection

The IAM Handwriting Database was selected for the initial handwriting recognition research.

IAM provides handwritten English text samples suitable for training and evaluating handwriting recognition models.

### 9.2 Dataset Export

The dataset was exported using:

`src/preprocessing/export_iam.py`

The export process prepared the IAM data for the SHIE training pipeline.

### 9.3 Dataset Distribution

The exported dataset contains:

| Dataset Split | Number of Samples |
| ------------- | ----------------- |
| Training      | 6,482             |
| Validation    | 976               |
| Testing       | 2,915             |
| Total         | 10,373            |

The exported dataset audit reported:

Empty text samples: 0

Non-ASCII text samples: 0

### 9.4 Vocabulary Construction

The character vocabulary was built using the training dataset.

This is important because vocabulary construction must not use validation or test labels to influence the training configuration.

Recorded vocabulary statistics:

| Property                       | Value |
| ------------------------------ | ----- |
| Training vocabulary characters | 79    |
| `CTC` blank class            | 1     |
| Total output classes           | 80    |
| Blank index                    | 0     |

The vocabulary configuration is maintained in:

`configs/shie_vocabulary.json`

### 9.5 Dataset Split Policy

The three dataset splits have separate responsibilities:

Training set: Used to optimize model parameters.

Validation set: Used to monitor performance, analyze errors and guide development decisions.

Test set: Reserved for independent final evaluation.

The test set must not be used to select preprocessing parameters, tune model architecture or make repeated development decisions.

## 10. SHIE Model Architecture

---

### 10.1 Architecture Overview

The current SHIE model follows a `CNN` + `BiLSTM` + `CTC` architecture.

The architecture combines visual feature extraction with sequence modeling.

The overall pipeline is:

Handwritten Image → `CNN` Feature Extraction → Sequence Conversion → `BiLSTM` → Linear Classifier → `CTC` Decoding → Recognized Text

### 10.2 Convolutional Neural Network (CNN)

The `CNN` extracts visual features from the handwritten input image.

It learns patterns such as:

Edges

Curves

Stroke direction

Character components

Local visual structures

The recorded `CNN` channel configuration is:

`32 → 64 → 128 → 256`

The input image uses a single grayscale channel.

### 10.3 Image Height

The original handwritten image is resized to a fixed height of 32 pixels.

The original aspect ratio is preserved.

This allows the model to process images with different widths while maintaining a consistent input height.

### 10.4 Bidirectional LSTM

After `CNN` feature extraction, the visual features are converted into a horizontal sequence.

A Bidirectional Long Short-Term Memory network processes the sequence.

Recorded configuration:

| Parameter        | Value         |
| ---------------- | ------------- |
| Hidden Size      | 256           |
| Number of Layers | 2             |
| Direction        | Bidirectional |

The forward LSTM processes the sequence from left to right.

The backward LSTM processes it from right to left.

Combining both directions provides contextual information from both sides of a character or word.

### 10.5 Linear Classification Layer

The `BiLSTM` outputs are passed through a linear layer.

The output dimension is 80 classes, corresponding to the vocabulary plus the `CTC` blank class.

### 10.6 Connectionist Temporal Classification (CTC)

`CTC` is used because the training data contains image-level text labels rather than exact character-level positions.

It allows the model to learn alignment between image sequences and text sequences without requiring manually annotated character boundaries.

`CTC` introduces a blank token and collapses repeated predictions during decoding.

For example, a raw sequence such as:

blank, h, h, blank, e, e, l, l, blank, o

is decoded into:

helo

The exact output depends on the predicted sequence. The example illustrates repeated-token collapsing and blank removal.

### 10.7 Why CTC Was Selected

`CTC` is suitable for line-level handwriting recognition because character boundaries are difficult to annotate manually.

It enables the model to learn sequence alignment directly from image and transcription pairs.

## 11. Training Pipeline Development

---

Several supporting components were developed to create a complete training pipeline.

### 11.1 Dataset Loader

The IAM dataset loader is responsible for:

Loading images.

Reading transcriptions.

Resizing images.

Normalizing pixel values.

Preparing target sequences.

Calculating sequence lengths.

The recorded image preprocessing uses:

Grayscale input.

Target image height: 32 pixels.

Aspect-ratio preservation.

OpenCV `INTER_AREA` resizing.

Normalized pixel values between 0 and 1.

The image convention is:

White pixels: 1

Dark pixels: 0

### 11.2 Horizontal Stride

The `CNN` uses a horizontal stride configuration that reduces the image width by approximately a factor of two.

The recorded output sequence length is:

`resized_width // 2`

The horizontal stride was investigated through a feasibility audit before any architectural changes were considered.

### 11.3 Collate Function

The collate_iam_batch function prepares samples into batches.

Images can have different widths, so they need to be padded to a common width within a batch.

The function also prepares target sequences and associated length information required by `CTC`.

The batch width is padded to a multiple compatible with the horizontal stride.

### 11.4 WidthBucketBatchSampler

A width-based batch sampler groups images with similar widths.

This reduces unnecessary padding.

Benefits include:

More efficient memory usage.

Less wasted computation.

Better batch utilization.

More predictable training behavior.

The training loader uses shuffled width buckets, while the validation loader uses deterministic ordering.

### 11.5 CTC Loss Wrapper

A custom `CTC` loss wrapper was developed to validate the tensors and sequence lengths before calculating the loss.

Important responsibilities include:

Validating model output dimensions.

Checking target token IDs.

Checking input and target sequence lengths.

Verifying `CTC` feasibility.

Converting logits into log probabilities.

Reordering tensors into the expected `CTC` format.

Calling PyTorch's CTCLoss.

This validation layer helps detect invalid training samples and tensor-shape errors.

### 11.6 CTC Decoder

The decoder converts model output sequences into text.

The current implementation uses greedy decoding.

It selects the most likely class at each time step, collapses repeated labels and removes blank tokens.

Greedy decoding is computationally efficient and is useful for establishing the initial recognition pipeline.

## 12. CTC Feasibility and Technical Audits

---

Before proceeding with model optimization, the sequence dimensions were audited.

This was important because `CTC` requires sufficient input time steps to align with the target sequence.

### 12.1 Tensor Shape Verification

A model test was performed using an input tensor:

[2, 1, 32, 256]

Recorded transformations:

Stage

Tensor Shape

Input

[2, 1, 32, 256]

`CNN` Output

[2, 256, 2, 128]

Sequence Output

[2, 128, 80]

This confirmed that the model produced the expected 80-class sequence output.

The `CTC` loss was also tested through forward and backward operations.

Recorded GPU memory consumption during this small test was approximately 56.67 MB.

### 12.2 Stride-2 Feasibility Audit

An audit was performed to determine whether the horizontal stride caused any samples to become infeasible for `CTC` training.

**Result:**

Problematic samples: 0

Feasibility: 100%

### 12.3 Training and Validation Sequence Audit

The audit covered 7,458 training and validation samples.

| Statistic                  | Training | Validation |
| -------------------------- | -------- | ---------- |
| Samples                    | 6,482    | 976        |
| Average input length       | 233.97   | 244.41     |
| Average target length      | 43.39    | 43.11      |
| Average slack              | 189.80   | 200.49     |
| Minimum slack              | 16       | 15         |
| `CTC` infeasible samples | 0        | 0          |

The minimum recorded slack was positive.

Therefore, the current horizontal stride was not identified as a `CTC` feasibility bottleneck.

**Technical decision:** Do not change the horizontal stride without new experimental evidence.

## 13. Model Training and Checkpoint History

---

### 13.1 Training Environment

The initial SHIE model training was performed locally using the NVIDIA GTX 1650 GPU.

The training process successfully detected `CUDA`.

The recorded training output included:

Device: `CUDA`

GPU: NVIDIA GeForce GTX 1650

Training batches: 811

Validation batches: 122

The training configuration used a fixed random seed of 42.

### 13.2 Checkpoint Management

The model training pipeline maintains checkpoints.

Important files:

| Checkpoint          | Purpose                             |
| ------------------- | ----------------------------------- |
| best_model.pth      | Best recorded validation checkpoint |
| last_checkpoint.pth | Latest training state               |

### 13.3 Best Checkpoint

The best checkpoint was recorded at:

Epoch 13

File:

`checkpoints/shie/best_model.pth`

This checkpoint became the reference model for subsequent validation analysis and preprocessing experiments.

### 13.4 Training Documentation Limitation

The exact complete historical training configuration, per-epoch loss values, optimizer settings and learning-rate schedule are not reproduced in this document because the full original training logs are not included in the current record.

These details should be recovered from the training configuration, checkpoint metadata and saved terminal logs.

They must not be reconstructed from assumptions.

## 14. Validation Evaluation and Performance Profiling

---

After training, the best checkpoint was evaluated using the IAM validation dataset.

The main evaluation metrics were Character Error Rate and Word Error Rate.

### 14.1 Character Error Rate (CER)

`CER` measures the number of character-level edit operations required to convert a predicted transcription into the reference transcription.

The formula is:

`CER` = (Substitutions + Deletions + Insertions) / Reference Characters

Lower `CER` indicates better character recognition.

### 14.2 Word Error Rate (WER)

`WER` measures word-level transcription errors.

`WER` = (Word Substitutions + Word Deletions + Word Insertions) / Reference Words

Lower `WER` indicates better word recognition.

### 14.3 Initial Validation Profile

The recorded initial validation profile was:

| Metric               | Result   |
| -------------------- | -------- |
| Validation Samples   | 976      |
| `CER`              | 7.7934%  |
| `WER`              | 26.9213% |
| Reference Characters | 42,074   |
| Reference Words      | 8,900    |
| Exact Transcriptions | 144      |

The recorded character error distribution was:

| Error Type    | Count |
| ------------- | ----- |
| Substitutions | 2,187 |
| Deletions     | 710   |
| Insertions    | 382   |
| Total Errors  | 3,279 |

The recorded word-level edit errors totalled 2,396.

### 14.4 Per-Sample Performance Distribution

The validation analysis also showed:

| Statistic               | Result |
| ----------------------- | ------ |
| Median `CER`          | 6.667% |
| 75th Percentile `CER` | 11.11% |
| 90th Percentile `CER` | 16.95% |
| 95th Percentile `CER` | 20.61% |
| 99th Percentile `CER` | 33.33% |
| Maximum `CER`         | 64.29% |

The results indicate that the model performs considerably better on some handwriting samples than others.

### 14.5 Width-Based Analysis

The validation samples were divided into width categories.

| Category | Samples | CER                          | WER                          |
| -------- | ------- | ---------------------------- | ---------------------------- |
| Short    | 596     | 8.9663%                      | 29.6317%                     |
| Medium   | 379     | 6.1121%                      | 22.9485%                     |
| Long     | 1       | Not statistically meaningful | Not statistically meaningful |

The short category showed worse recognition performance than the medium category.

However, the long category contains only one sample, so no meaningful general conclusion can be drawn from it.

### 14.6 Validation Baseline Discrepancy — Resolved

A discrepancy was initially observed between the original validation profile and the baseline reported by the first quantitative CLAHE experiment.

Initial validation profile:

- CER: 7.7934%
- WER: 26.9213%

The first CLAHE experiment reported a different INTER_AREA baseline:

- CER: 7.9408%
- WER: 27.7416%

A source-code investigation identified an inconsistent BiLSTM inference implementation in `src/shie/evaluate_clahe.py`.

The original implementation called:

```python
logits = model(images)
```

However, the validation profiling implementation passed the actual input sequence lengths:

```python
logits = model(
    images,
    input_lengths=input_lengths
)
```

The model uses packed sequences when input lengths are supplied. Without these lengths, the BiLSTM processes padded sequence regions, which can affect its backward recurrent computations.

The CLAHE evaluation implementation was corrected to use length-aware inference.

After correction, the INTER_AREA baseline reproduced the original validation profile:

- CER: 7.793412%
- WER: 26.921348%
- Validation samples: 976

**Conclusion:** The baseline discrepancy was resolved. Length-aware inference is required for consistent SHIE validation.

The original test dataset remained untouched throughout this investigation.

## 15. Character-Level Error Analysis

---

Aggregate `CER` alone does not explain why the model makes mistakes.

Therefore, character-level error analysis was performed.

The objective was to identify character pairs that the model frequently confuses.

### 15.1 Major Character Confusions

The analysis identified the following major substitution patterns:

| Actual Character | Predicted Character | Recorded Occurrences |
| ---------------- | ------------------- | -------------------- |
| a                | o                   | 92                   |
| u                | n                   | 59                   |
| o                | a                   | 51                   |
| r                | s                   | 45                   |
| m                | n                   | 34                   |

Some counts may vary slightly between alignment runs because edit-distance alignment can have different valid tie-breaking paths.

The total edit distance remains stable even when individual operation assignments vary.

### 15.2 Interpretation

These confusions suggest that the model struggles with certain visually similar handwritten character structures.

Examples:

a and o may share similar rounded shapes.

u and n may differ mainly in their stroke structure.

r and s can be difficult to distinguish in some handwriting styles.

m and n may have similar connected humps.

These are hypotheses for further visual investigation, not definitive explanations for every error.

### 15.3 Case Sensitivity

A case-insensitive analysis reduced the error count by only approximately 80.

This suggests that letter case is not the dominant source of recognition errors.

### 15.4 Space Errors

The analysis also identified:

185 deleted spaces.

95 inserted spaces.

48 substitutions involving spaces.

This indicates that word-boundary recognition is another area worth investigating.

## 16. Forced Alignment Analysis

---

### 16.1 Objective

The next step was to investigate where the model's predictions were going wrong within individual handwritten lines.

For this purpose, a forced alignment module was implemented.

Files:

`src/shie/forced_alignment.py`

`src/shie/analyze_visual_errors.py`

### 16.2 How Forced Alignment Works

`CTC` training does not require manually annotated character positions.

However, visual error analysis benefits from approximate character-level positions.

Forced alignment uses the reference transcription and the model's output probabilities to estimate the most likely alignment between the target characters and the output time steps.

The target sequence is expanded using blank symbols:

blank, char, blank, char, blank, ...

A Viterbi-style dynamic programming procedure finds a high-scoring path through this expanded sequence.

This produces approximate character spans in the input sequence.

### 16.3 Important Limitation

Forced alignment does not provide ground-truth character bounding boxes.

The estimated positions are model-based approximations.

The resulting spans should not be treated as manually verified character boundaries or calibrated confidence values.

### 16.4 Recorded Results

The successful analysis reported:

| Metric                | Result |
| --------------------- | ------ |
| Validation Samples    | 976    |
| Successful Alignments | 976    |
| Alignment Failures    | 0      |
| Substitution Pairs    | 610    |
| Annotated Lines       | 832    |

The alignment analysis also reported:

2,185 substitutions.

711 deletions.

377 insertions.

3,273 total edit errors.

Small differences from earlier edit-operation counts are attributable to alignment tie-breaking.

## 17. Character Crop Analysis

---

### 17.1 Objective

After forced alignment, approximate character regions could be extracted from the original handwritten images.

The purpose was to visually inspect the model's difficult character confusions.

### 17.2 Initial Issue

The first character crop analysis mistakenly used images containing red alignment overlays.

Those overlays were not suitable for studying the original character appearance.

The implementation was corrected.

### 17.3 Corrected Implementation

The corrected implementation uses:

character_crop_analyzer.py

It obtains the original images through IAMDataset and extracts approximate regions using the `CTC` alignment spans.

This ensures that the crops come from the original grayscale images rather than annotated visualizations.

### 17.4 Generated Character Crop Groups

The analysis generated 20 examples for each of the following confusion pairs:

| Confusion Pair | Crops |
| -------------- | ----- |
| a → o         | 20    |
| u → n         | 20    |
| o → a         | 20    |
| r → s         | 20    |
| m → n         | 20    |

Total

100

No crops were skipped in the successful generation run.

### 17.5 Selection Strategy

The crops were selected from difficult examples using low mean target log probability.

Therefore, these 100 crops represent a difficult subset rather than a random sample of all character predictions.

### 17.6 Visual Observations

The contact sheets were inspected.

Some observations suggested:

Certain characters have very similar visual structures.

Thin or faint strokes can make recognition difficult.

The r → s confusion sometimes requires additional surrounding context.

Local character crops may not contain sufficient information to understand the entire handwriting structure.

These observations should guide future experiments, but further quantitative testing is required.

## 18. Image Preprocessing Experiments

---

### 18.1 Why Preprocessing Was Investigated

The quality of image preprocessing can significantly influence handwriting recognition.

The `CNN` learns visual patterns from the images it receives.

If important strokes are lost or background noise is amplified, recognition performance may deteriorate.

Therefore, several preprocessing methods were compared visually.

### 18.2 Implemented Comparison

The experiment was executed using:

python -m src.shie.preprocessing_comparison

Output directory:

`experiments/shie/preprocessing_comparison/`

The experiment compared four image variants.

Variant A: `INTER_AREA`

This is the original SHIE preprocessing method.

The image is resized to the target height while preserving its aspect ratio.

OpenCV's `INTER_AREA` interpolation is commonly used for image resizing and is suitable for image reduction.

Variant B: `INTER_CUBIC`

Cubic interpolation was tested as an alternative resizing method.

The purpose was to investigate whether it preserved handwritten stroke details differently.

Variant C: `CLAHE`

`CLAHE` stands for Contrast Limited Adaptive Histogram Equalization.

It improves local contrast by dividing the image into smaller regions and applying contrast enhancement.

Contrast limiting reduces excessive amplification.

Variant D: Adaptive Thresholding

Adaptive thresholding converts the grayscale image into a binary image using locally calculated thresholds.

The objective was to investigate whether separating foreground strokes from the background would help recognition.

### 18.3 CLAHE Parameters

The visual comparison used:

Clip limit: 2.0

Tile grid size: 8 × 8

`CLAHE` was applied to the resized grayscale image.

### 18.4 Visual Comparison Results

The experiment generated 20 comparisons for each of the five major confusion pairs.

| Confusion Pair | Comparisons | Skipped |
| -------------- | ----------- | ------- |
| a → o         | 20          | 0       |
| u → n         | 20          | 0       |
| o → a         | 20          | 0       |
| r → s         | 20          | 0       |
| m → n         | 20          | 0       |
| Total          | 100         | 0       |

The output included:

comparison_index.csv

summary.json

Per-pair comparison images

Contact sheets

### 18.5 Visual Observations

`INTER_AREA`: Maintained the existing visual appearance and served as the reference preprocessing method.

`INTER_CUBIC`: Looked broadly similar to `INTER_AREA`, without an obvious visual advantage.

`CLAHE`: Made some faint strokes more visible but could also amplify background noise.

Adaptive Thresholding: Produced harsher binary images and could remove subtle grayscale information.

These were qualitative visual observations only.

They did not establish that any alternative method improved recognition accuracy.

## 19. Quantitative CLAHE Experiment

---

### 19.1 Experiment Identification

Experiment ID: SHIE-EXP-001

Experiment Name: `INTER_AREA` vs `CLAHE` – Quantitative Validation

Execution Date: 6 December 2026

Experiment Type: Inference-time preprocessing comparison

Status: Completed

### 19.2 Research Question

Does applying `CLAHE` preprocessing to IAM validation images improve the recognition performance of the existing SHIE model?

### 19.3 Hypothesis

`CLAHE` may improve recognition by enhancing faint handwritten strokes and increasing local contrast.

However, it may also amplify noise or change the visual patterns learned by the existing model.

The experiment was designed to measure the actual effect rather than assuming that higher contrast would improve recognition.

### 19.4 Experimental Design

Two inference conditions were compared.

Condition A: Baseline `INTER_AREA`

The original IAM preprocessing pipeline was used.

Condition B: `CLAHE`

The same resized grayscale image was enhanced using `CLAHE` before normalization.

Both conditions used:

The same trained checkpoint.

The same validation dataset.

The same model architecture.

The same decoder.

The same evaluation procedure within the experiment.

No model training was performed.

The test split was not accessed.

### 19.5 Experimental Configuration

| Parameter            | Value           |
| -------------------- | --------------- |
| Dataset              | IAM Validation  |
| Validation Samples   | 976             |
| Checkpoint           | best_model.pth  |
| Checkpoint Epoch     | 13              |
| Device               | `CUDA`        |
| GPU                  | NVIDIA GTX 1650 |
| Target Image Height  | 32              |
| `CLAHE` Clip Limit | 2.0             |
| `CLAHE` Tile Grid  | 8 × 8          |
| Training Performed   | No              |
| Test Split Accessed  | No              |

### 19.6 CLAHE Operation Order

The operation order was:

Load the original IAM image through IAMDataset.

Apply the existing `INTER_AREA` resize.

Convert normalized image data back to uint8 grayscale.

Apply `CLAHE`.

Convert the result back to normalized floating-point values.

Pass the resulting image through the existing SHIE model.

This is an inference-time preprocessing experiment.

It does not represent a model trained with `CLAHE`.

### 19.7 Experimental Results

**Character Error Rate**

| Preprocessing  | CER       |
| -------------- | --------- |
| `INTER_AREA` | 7.940771% |
| `CLAHE`      | 9.088748% |

**Word Error Rate**

| Preprocessing  | WER        |
| -------------- | ---------- |
| `INTER_AREA` | 27.741573% |
| `CLAHE`      | 30.325843% |

**Error Counts**

| Error Type              | INTER_AREA | CLAHE |
| ----------------------- | ---------- | ----- |
| Character Substitutions | 2,188      | 2,560 |
| Character Deletions     | 776        | 831   |
| Character Insertions    | 377        | 433   |
| Total Character Errors  | 3,341      | 3,824 |
| Word Substitutions      | 2,072      | 2,270 |
| Word Deletions          | 304        | 335   |
| Word Insertions         | 93         | 94    |
| Total Word Errors       | 2,469      | 2,699 |

**Absolute Metric Changes**

| Metric  | Change                    |
| ------- | ------------------------- |
| `CER` | +1.1480 percentage points |
| `WER` | +2.5843 percentage points |

Positive changes indicate worse performance.

**Relative Error Change**

The experiment reported:

| Metric  | Relative Change   |
| ------- | ----------------- |
| `CER` | 14.4567% increase |
| `WER` | 9.3155% increase  |

**Prediction Changes**

The model produced different predictions for:

661 out of 976 samples.

This represents approximately 67.7% of the validation samples.

The fact that predictions changed does not itself indicate improvement. In this experiment, the aggregate metrics became worse.

### 19.8 Interpretation

`CLAHE` increased local image contrast, but this did not translate into improved recognition performance.

The existing model was trained using `INTER_AREA` preprocessing.

Applying `CLAHE` at inference time changes the input image distribution relative to the images used during training.

Possible explanations include:

`CLAHE` amplified background noise.

Some naturally thin strokes became visually altered.

The relative contrast between character components changed.

The model encountered input patterns that differed from its training distribution.

Some visually similar characters may have become harder for the model to distinguish.

These are possible explanations, not individually proven causes.

### 19.9 Conclusion

The evaluated `CLAHE` configuration did not improve the inference performance of the existing SHIE checkpoint.

`CER` increased from 7.9408% to 9.0887%.

`WER` increased from 27.7416% to 30.3258%.

Therefore, the existing `INTER_AREA` preprocessing will remain the baseline for the current model.

This experiment does not establish that `CLAHE` can never be useful. A separately trained model using `CLAHE` would be a different experiment.

### 19.10 Experiment Output Files

The experiment generated:

`experiments/shie/clahe_validation/predictions_comparison.csv`

`experiments/shie/clahe_validation/summary.json`

The JSON summary records the configuration, checkpoint, metrics, error counts and experiment safeguards.

### 19.11 Corrected Evaluation After Inference Fix

Following the discovery of inconsistent BiLSTM inference, the evaluation implementation was corrected to pass actual input sequence lengths to the model.

The corrected inference call uses:

```python
logits = model(
    images,
    input_lengths=input_lengths
)
```

The experiment was executed again using the same checkpoint, validation dataset and CLAHE configuration.

#### Corrected Experimental Results

| Metric             | INTER_AREA |      CLAHE |
| ------------------ | ---------: | ---------: |
| Validation Samples |        976 |        976 |
| CER                |  7.793412% |  8.996055% |
| WER                | 26.921348% | 29.887640% |
| Character Errors   |      3,279 |      3,785 |
| Word Errors        |      2,396 |      2,660 |

#### Character Error Distribution

| Error Type    | INTER_AREA | CLAHE |
| ------------- | ---------: | ----: |
| Substitutions |      2,187 | 2,572 |
| Deletions     |        710 |   760 |
| Insertions    |        382 |   453 |
| Total         |      3,279 | 3,785 |

#### Word Error Distribution

| Error Type    | INTER_AREA | CLAHE |
| ------------- | ---------: | ----: |
| Substitutions |      2,054 | 2,285 |
| Deletions     |        235 |   261 |
| Insertions    |        107 |   114 |
| Total         |      2,396 | 2,660 |

#### Performance Change

| Metric |           Absolute Change | Relative Error Increase |
| ------ | ------------------------: | ----------------------: |
| CER    | +1.2026 percentage points |                  15.43% |
| WER    | +2.9663 percentage points |                  11.02% |

Predictions changed in 673 out of 976 validation samples.

#### Experimental Interpretation

The corrected INTER_AREA baseline reproduced the original validation profile:

- Original validation CER: 7.7934%
- Corrected INTER_AREA CER: 7.7934%
- Original validation WER: 26.9213%
- Corrected INTER_AREA WER: 26.9213%

This confirms that the inference inconsistency was successfully corrected.

The evaluated inference-time CLAHE configuration increased both CER and WER.

Therefore, CLAHE did not improve the recognition performance of the existing checkpoint.

The current INTER_AREA preprocessing pipeline will remain the reference baseline.

This result applies specifically to inference-time CLAHE applied to a model trained using INTER_AREA preprocessing. It does not establish whether a separately trained model using CLAHE could perform better.

#### Experimental Safeguards

- Validation split only.
- Test split not accessed.
- No additional model training.
- Same epoch-13 checkpoint.
- Same model architecture.
- Length-aware BiLSTM inference used in both conditions.

#### Output Files

- `experiments/shie/clahe_validation/predictions_comparison.csv`
- `experiments/shie/clahe_validation/summary.json`

**Final Decision:** Retain INTER_AREA as the SHIE preprocessing baseline.

### 19.12 Sample-Level CLAHE Impact Analysis

#### Objective

The objective was to investigate how inference-time CLAHE affected individual validation samples rather than relying exclusively on aggregate CER and WER.

The analysis used the existing prediction comparison CSV generated by the corrected quantitative CLAHE experiment.

#### Dataset and Experimental Safeguards

| Property                  | Value      |
| ------------------------- | ---------- |
| Dataset                   | IAM        |
| Split                     | Validation |
| Samples                   | 976        |
| Baseline preprocessing    | INTER_AREA |
| Alternative preprocessing | CLAHE      |
| Model checkpoint          | Epoch 13   |
| Training performed        | No         |
| Checkpoint modified       | No         |
| Test split accessed       | No         |

The analysis was performed using previously generated predictions. No new model inference was required.

#### Sample-Level CER Classification

Each sample was classified according to the difference between its baseline CER and CLAHE CER.

| Category  | Samples | Percentage |
| --------- | ------: | ---------: |
| Improved  |     164 |     16.80% |
| Degraded  |     386 |     39.55% |
| Unchanged |     426 |     43.65% |
| Total     |     976 |       100% |

The number of samples experiencing CER degradation was substantially higher than the number showing improvement.

#### Sample-Level WER Classification

| Category  | Samples | Percentage |
| --------- | ------: | ---------: |
| Improved  |     127 |     13.01% |
| Degraded  |     278 |     28.48% |
| Unchanged |     571 |     58.50% |
| Total     |     976 |       100% |

WER remained unchanged for more samples than CER, but degradation still exceeded improvement.

#### Prediction Changes

| Prediction Status     | Samples |
| --------------------- | ------: |
| Predictions changed   |     673 |
| Predictions unchanged |     303 |
| Total                 |     976 |

Approximately 68.95% of validation predictions changed after applying CLAHE.

A changed prediction does not necessarily indicate a changed error rate. Some different predictions can have identical CER or WER.

#### Mean Sample-Level Metrics

The following measurements are macro averages, where every validation sample contributes equally.

| Metric          | INTER_AREA |    CLAHE |
| --------------- | ---------: | -------: |
| Mean sample CER |    7.9410% |  9.3940% |
| Mean sample WER |   27.4812% | 30.8022% |

Mean sample-level CER increased by approximately 1.4530 percentage points.

Mean sample-level WER increased by approximately 3.3211 percentage points.

These values must be distinguished from aggregate micro-averaged CER and WER reported in Section 19.11.

#### Character-Level Edit Operations

The analysis used Levenshtein dynamic programming to obtain diagnostic character alignments.

| Operation     | INTER_AREA | CLAHE | Change |
| ------------- | ---------: | ----: | -----: |
| Substitutions |      2,187 | 2,572 |   +385 |
| Deletions     |        710 |   760 |    +50 |
| Insertions    |        382 |   453 |    +71 |
| Total         |      3,279 | 3,785 |   +506 |

Substitutions contributed the largest increase in character-level errors.

The alignment uses deterministic tie-breaking. Operation counts are diagnostic and may differ slightly from another optimal alignment when multiple alignments have the same edit distance.

#### Character Confusion Observations

Selected character confusion pairs showed the following changes:

| Confusion Pair | INTER_AREA | CLAHE | Change |
| -------------- | ---------: | ----: | -----: |
| t → f         |         18 |    38 |    +20 |
| f → t         |         27 |    36 |     +9 |
| l → t         |         18 |    31 |    +13 |
| o → a         |         51 |    63 |    +12 |
| u → a         |         25 |    36 |    +11 |
| a → o         |         93 |    86 |     -7 |
| r → s         |         45 |    42 |     -3 |

These observations indicate that preprocessing changes can affect different character patterns differently.

They do not independently establish the visual cause of each recognition error.

#### Interpretation

The sample-level results show that CLAHE improved 164 samples but degraded 386 samples according to CER.

The number of degraded samples was more than twice the number of improved samples.

The mean sample-level CER and WER also increased.

The character-level analysis showed an increase of 506 total edit operations, with substitutions contributing the largest increase.

Some individual confusion pairs improved, while others became more frequent.

This demonstrates why preprocessing methods must be evaluated across the complete validation dataset rather than selected based on a few visually improved samples.

#### Conclusion

The evaluated inference-time CLAHE configuration did not provide a reliable improvement to the existing SHIE checkpoint.

Although some individual samples benefited, the overall sample-level and aggregate evaluation results were worse.

Therefore, INTER_AREA remains the preprocessing baseline for the current model.

A separately trained model using CLAHE remains a possible future experiment and must not be treated as equivalent to this inference-only evaluation.

#### Experiment Output Files

Output directory:

`experiments/shie/clahe_impact/`

Generated files:

- `sample_level_analysis.csv`
- `character_confusion_comparison.csv`
- `summary.json`

Source module:

`src/shie/analyze_clahe_impact.py`

### 19.13 Validation Difficulty and Preprocessing Impact Analysis

**Objective:** Investigate whether CLAHE's effect on SHIE recognition varies with reference transcription length and the existing model's baseline recognition difficulty.

**Input:**

- `experiments/shie/clahe_validation/predictions_comparison.csv`
- 976 validation samples.
- Existing INTER_AREA and CLAHE predictions and per-sample CER/WER values.

**Methodology:**

1. Grouped samples into four approximately equal-sized reference-length quartiles (Q1–Q4).
2. Grouped samples by baseline CER:
   - Exact: CER = 0%.
   - Very low: 0% < CER <= 5%.
   - Low: 5% < CER <= 10%.
   - Moderate: 10% < CER <= 20%.
   - High: CER > 20%.
3. Compared mean and median sample-level CER/WER changes and the counts of improved, degraded and unchanged samples.
4. Used the existing prediction comparison CSV. No model inference or training was performed.

**Reference-length results:**

| Group | Samples | INTER_AREA mean CER | CLAHE mean CER | CER change |
| ----- | ------: | ------------------: | -------------: | ---------: |
| Q1    |     244 |             8.7835% |       11.3864% | +2.6029 pp |
| Q2    |     244 |             7.0427% |        8.4452% | +1.4025 pp |
| Q3    |     244 |             7.7445% |        8.8608% | +1.1163 pp |
| Q4    |     244 |             8.1932% |        8.8835% | +0.6903 pp |

All four reference-length groups experienced higher mean CER and WER under CLAHE. Q1 showed the largest mean CER deterioration, while Q4 showed the smallest. The quartiles are rank-based; their exact character-length boundaries were not recorded in this experiment.

**Baseline-difficulty results:**

| Baseline difficulty | Samples | INTER_AREA mean CER | CLAHE mean CER | CER change |
| ------------------- | ------: | ------------------: | -------------: | ---------: |
| Exact               |     144 |             0.0000% |        1.8939% | +1.8939 pp |
| Very low            |     246 |             3.2856% |        4.6457% | +1.3601 pp |
| Low                 |     305 |             7.5343% |        8.9065% | +1.3722 pp |
| Moderate            |     228 |            13.9949% |       15.7874% | +1.7925 pp |
| High                |      53 |            27.4214% |       27.1121% | -0.3093 pp |

The Exact, Very low, Low and Moderate groups experienced higher mean CER under CLAHE. The High group showed a small mean CER improvement of 0.3093 percentage points and a mean WER improvement of 0.9425 percentage points.

In the High group:

- 22 samples improved in CER.
- 17 samples degraded in CER.
- 14 samples remained unchanged.

The High group contains only 53 samples, so this small improvement is exploratory and does not justify changing the preprocessing pipeline.

**Important observations:**

- CLAHE degraded all four reference-length groups on mean CER.
- The largest reference-length-group deterioration occurred in Q1 (+2.6029 percentage points).
- The Exact group contained 144 baseline-correct samples; 43 became worse under CLAHE and 101 remained unchanged.
- The High baseline-difficulty group showed a small improvement, but its limited sample count requires further investigation.
- Median sample-level CER and WER changes were zero across all reported groups.
- The difficulty bands are defined using baseline CER, so their results are descriptive comparisons and do not establish a causal relationship between difficulty and CLAHE response.
- These are macro-averaged sample-level measurements and must not be confused with aggregate micro-averaged validation CER/WER.

**Conclusion:**

The grouped analysis supports retaining INTER_AREA for the existing SHIE checkpoint. CLAHE worsened mean recognition performance across every reference-length quartile and four of the five baseline-difficulty groups. The slight improvement in the High group is insufficient evidence for adopting CLAHE.

**Safety and reproducibility:**

- Validation split only.
- Test split not accessed.
- No model loaded.
- No inference performed.
- No training performed.
- No checkpoint modified.

**Output files:**

- `experiments/shie/validation_difficulty/sample_difficulty_analysis.csv`
- `experiments/shie/validation_difficulty/summary.json`

**Script:** `src/shie/analyze_validation_difficulty.py`

### 19.14 Experiment 21 — Original Image Characteristics and Recognition Difficulty Analysis

**Date:** 2026-12-09
**Dataset:** IAM Validation Split
**Samples Analyzed:** 976
**Model Inference:** Not performed
**Training:** Not performed
**Test Split Accessed:** No

#### Objective

Investigate whether measurable characteristics of original IAM handwritten line images are associated with SHIE baseline recognition difficulty.

The analysis uses the original grayscale images before SHIE resizing or any additional preprocessing.

#### Image Characteristics

The following features were extracted:

1. Original image width.
2. Original image height.
3. Aspect ratio.
4. Mean grayscale brightness.
5. Grayscale standard deviation.
6. Intensity range (95th percentile - 5th percentile).
7. Dark pixel ratio at threshold 128.
8. Dark pixel ratio at threshold 200.
9. Approximate Otsu foreground/ink ratio.

#### Methodology

- Loaded existing validation annotations and baseline prediction results.
- Matched records using `sample_id`.
- Retrieved original images through their annotation `image_path`.
- Verified actual image dimensions against annotation metadata.
- Extracted grayscale image characteristics.
- Calculated Spearman rank correlations between image features and baseline CER/WER.
- Generated feature-wise rank quartile comparisons.
- No model loading, inference, training, or test-set access.

#### Validation Integrity

- Validation samples: 976
- Matched prediction records: 976
- Image dimension metadata mismatches: 0
- Test split accessed: No

#### Baseline Metrics

| Metric            |   Result |
| ----------------- | -------: |
| Mean sample CER   |  7.9410% |
| Median sample CER |  6.6667% |
| Mean sample WER   | 27.4812% |
| Median sample WER | 25.0000% |

#### Strongest Spearman Correlations

| Feature                      | Target | Correlation |
| ---------------------------- | ------ | ----------: |
| Original width               | CER    |   -0.223756 |
| Aspect ratio                 | CER    |   -0.223756 |
| Intensity range              | CER    |   -0.176513 |
| Otsu ink ratio               | CER    |   -0.172201 |
| Dark pixel ratio (200)       | CER    |   -0.169643 |
| Original width               | WER    |   -0.160974 |
| Dark pixel ratio (128)       | CER    |   -0.142532 |
| Intensity range              | WER    |   -0.128241 |
| Grayscale standard deviation | CER    |   -0.124674 |

#### Observations

1. Original image width showed the strongest observed negative association with baseline CER (Spearman ρ = -0.223756).
2. Aspect ratio showed an identical correlation with CER.
3. Grayscale intensity range and approximate ink occupancy also showed weak negative associations with CER.
4. The observed relationships are weak and do not establish causal relationships.
5. Image width may be confounded by reference transcription length.
6. Identical width and aspect-ratio correlations require further investigation of original image-height distribution.

#### Research Limitations

- Image-level ink ratios are approximate measurements, not actual handwriting stroke segmentation.
- Correlation does not establish causation.
- Reference transcription length may influence the observed relationships.
- The analysis does not establish that wider images or darker handwriting improve recognition.

#### Output Files

- `experiments/shie/image_characteristics/image_characteristics_analysis.csv`
- `experiments/shie/image_characteristics/feature_correlations.csv`
- `experiments/shie/image_characteristics/feature_quartile_analysis.csv`
- `experiments/shie/image_characteristics/summary.json`

#### Conclusion

Experiment 21 established a descriptive relationship between original IAM image characteristics and baseline recognition difficulty.

Original image width was the strongest observed feature associated with CER. However, reference-length confounding must be investigated before interpreting this relationship as an image-quality effect.

The existing SHIE model and INTER_AREA preprocessing configuration remain unchanged.

#### 19.14.1 Original Image Height and Quartile Analysis

Additional diagnostic analysis was performed on the original dimensions and feature quartiles of the 976 IAM validation images.

**Original image height findings:**

- Samples analyzed: 976
- Mean original height: 128 pixels
- Standard deviation: 0
- Minimum height: 128 pixels
- Maximum height: 128 pixels
- Unique original heights: 1

All validation images have an identical original height of 128 pixels.

Since aspect ratio is calculated as original width divided by original height, aspect ratio is a constant multiple of original width in this dataset. Consequently, their Spearman correlations are identical and they should not be interpreted as independent findings.

Original height has no variation and is excluded from further correlation analysis.

**Original width quartile findings:**

| Group | Mean Width | Mean Baseline CER | Mean Baseline WER |
| ----- | ---------: | ----------------: | ----------------: |
| Q1    |   1,271.48 |          10.4932% |          32.2263% |
| Q2    |   1,756.91 |           8.1509% |          28.8589% |
| Q3    |   2,080.92 |           7.4830% |          26.7709% |
| Q4    |   2,718.18 |           5.6368% |          22.0686% |

Recognition errors decreased consistently across the original-width quartiles.

However, this observation does not establish that wider images inherently improve recognition. Original width may be associated with reference transcription length, which can influence per-sample CER and WER.

**Other image characteristics:**

Intensity range, dark-pixel ratios, and Otsu ink ratio generally showed their lowest mean CER in Q3 rather than Q4. Mean brightness and grayscale standard deviation also displayed non-monotonic patterns.

These results do not justify changing the existing preprocessing pipeline.

**Conclusion:**

The width-related association requires further investigation with reference transcription length controlled. Experiment 22 will use partial Spearman correlation to examine whether image characteristics retain an association with recognition difficulty beyond reference length.

### 19.15 Experiment 22 — Reference-Length-Controlled Image Difficulty Analysis

**Status:** Completed
**Date:** 2026-12-10

#### Objective

Investigate whether the associations between original image characteristics and SHIE recognition errors persist after controlling for reference transcription length.

Experiment 21 identified negative associations between original image width and recognition error rates. However, image width may also be associated with the amount of text present in an image.

This experiment investigated whether reference length accounts for the observed associations.

#### Implementation

Script:

`src/shie/analyze_reference_length_control.py`

Input:

`experiments/shie/image_characteristics/image_characteristics_analysis.csv`

The experiment reused existing validation predictions and original image characteristics without loading the SHIE model or performing additional inference.

#### Statistical Method

Partial Spearman correlation was calculated by:

1. Converting the feature, recognition error and control variable into average ranks.
2. Regressing the ranked feature and ranked recognition error separately against the ranked control variable.
3. Calculating Pearson correlation between the resulting residuals.

Reference character count was used as the CER control variable.

Reference word count was used as the WER control variable.

Statistical significance was estimated using the conventional partial-correlation t approximation with n − 3 degrees of freedom.

Benjamini–Hochberg FDR correction was applied separately to the seven CER tests and seven WER tests.

Original height was excluded because all 976 exported validation images had a height of 128 pixels.

Aspect ratio was excluded because it was mathematically redundant with original width under constant image height.

#### Error Rate Validation Correction

The initial execution incorrectly restricted CER and WER to the interval [0, 1].

This restriction was corrected because insertion errors can cause the total edit distance to exceed the reference length.

The corrected implementation accepts finite, non-negative CER and WER values without imposing an upper bound of 1.

Additional diagnostics identified:

| Measurement                 |    Result |
| --------------------------- | --------: |
| Maximum sample CER          |  64.2857% |
| Maximum sample WER          | 120.0000% |
| Samples with CER above 100% |         0 |
| Samples with WER above 100% |         1 |

The sample with WER above 100% was `validation_000855`.

Reference:

`the roundabout , which was`

Prediction:

`the round - abent , waich mas o`

Reference word count: 5

Word edit distance: 6

WER: 120%

CER: 34.6154%

The sample was retained without clipping or modifying its error rates.

#### Data Integrity

| Check                       | Result   |
| --------------------------- | -------- |
| Validation samples analysed | 976      |
| Duplicate sample IDs        | 0        |
| Missing required values     | 0        |
| Reference character counts  | Verified |
| Reference word counts       | Verified |
| Validation-only sample IDs  | Verified |

#### Image Width and Reference Length

| Relationship                                | Spearman correlation |
| ------------------------------------------- | -------------------: |
| Original width vs reference character count |            +0.264972 |
| Original width vs reference word count      |            +0.200373 |

Original image width exhibited weak positive associations with both reference-length measurements.

#### CER Correlation Results

Control variable: reference character count.

| Image feature                | Raw Spearman rho | Partial Spearman rho |
| ---------------------------- | ---------------: | -------------------: |
| Original width               |        -0.223756 |            -0.246431 |
| Mean brightness              |        +0.111969 |            +0.108350 |
| Grayscale standard deviation |        -0.124674 |            -0.120882 |
| Intensity range P95-P5       |        -0.176513 |            -0.174947 |
| Dark pixel ratio (128)       |        -0.142532 |            -0.137847 |
| Dark pixel ratio (200)       |        -0.169643 |            -0.165237 |
| Otsu ink ratio               |        -0.172201 |            -0.167592 |

#### WER Correlation Results

Control variable: reference word count.

| Image feature                | Raw Spearman rho | Partial Spearman rho |
| ---------------------------- | ---------------: | -------------------: |
| Original width               |        -0.160974 |            -0.156123 |
| Mean brightness              |        +0.067771 |            +0.076562 |
| Grayscale standard deviation |        -0.080550 |            -0.086788 |
| Intensity range P95-P5       |        -0.128241 |            -0.132510 |
| Dark pixel ratio (128)       |        -0.096383 |            -0.104436 |
| Dark pixel ratio (200)       |        -0.115751 |            -0.124867 |
| Otsu ink ratio               |        -0.120529 |            -0.129456 |

#### Statistical Significance

All seven partial correlations for CER and all seven partial correlations for WER had FDR-adjusted p-values below 0.05 under the implemented statistical method.

The strongest partial CER associations were:

| Feature                | Partial rho | Adjusted p-value |
| ---------------------- | ----------: | ---------------: |
| Original width         |   -0.246431 |       4.1450e-14 |
| Intensity range P95-P5 |   -0.174947 |       1.3433e-07 |
| Otsu ink ratio         |   -0.167592 |       3.2959e-07 |

#### Findings

- Original image width remained the strongest measured image-feature association with both CER and WER after reference-length control.
- The negative width-CER association became slightly stronger after controlling for reference character count.
- The negative width-WER association became slightly weaker after controlling for reference word count.
- Reference length alone did not account for the observed width associations under the implemented partial-correlation method.
- Associations involving intensity range and ink-density proxies also persisted after reference-length control.
- All observed associations were relatively weak and do not establish causal relationships.

#### Limitations

- Partial Spearman correlation does not eliminate every possible confounding variable.
- Writer-level dependence was not explicitly accounted for.
- Several image characteristics may contain overlapping information.
- Statistical significance does not establish practical recognition improvement.
- Repeated exploration of the same validation split limits independent confirmation of the findings.
- Image width does not directly measure character size or usable visual detail.
- Reference transcription length is unavailable during ordinary production inference.

#### Engineering Decision

Retain the existing INTER_AREA preprocessing pipeline, SHIE architecture and trained checkpoint.

No architecture or preprocessing changes are justified solely by these observational correlations.

Investigate approximate character spatial resolution and sequence representation density before conducting controlled image-resolution interventions.

#### Experiment Integrity

- Validation split only.
- Test split not accessed.
- Model not loaded.
- Inference not performed.
- Training not performed.
- Image preprocessing not performed.
- Existing checkpoints unchanged.

#### Output Artifacts

`experiments/shie/reference_length_control/`

- `feature_length_correlations.csv`
- `partial_correlation_results.csv`
- `summary.json`

#### Conclusion

The experiment established that the observed negative associations between original image width and recognition errors persisted after controlling for corresponding reference lengths.

The findings motivate further investigation into horizontal character spatial resolution and sequence representation density, followed by controlled recognition experiments.

## 20. Experimental Findings and Technical Decisions

---

This section records the major findings from the development process.

| No. | Finding                                                                                                                                                        | Technical Decision                                                                                                 |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------ |
| 1   | The IAM dataset was successfully exported                                                                                                                      | Use the exported dataset for SHIE                                                                                  |
| 2   | Vocabulary contains 79 characters plus blank                                                                                                                   | Maintain 80 output classes                                                                                         |
| 3   | `CTC` feasibility audit found no infeasible samples                                                                                                          | Retain current horizontal stride                                                                                   |
| 4   | `CNN`-`BiLSTM`-`CTC` forward and backward operations worked                                                                                              | Continue with the current architecture                                                                             |
| 5   | Best recorded checkpoint was epoch 13                                                                                                                          | Use it for current analysis                                                                                        |
| 6   | Several character pairs are frequently confused                                                                                                                | Prioritize character-level error analysis                                                                          |
| 7   | Forced alignment succeeded on all validation samples                                                                                                           | Use approximate spans for visual analysis                                                                          |
| 8   | Visual `CLAHE` comparison did not prove accuracy improvement                                                                                                 | Conduct quantitative evaluation<br />                                                                              |
| 9   | Quantitative `CLAHE` inference increased `CER` and `WER`                                                                                                 | Retain `INTER_AREA` baseline                                                                                     |
| 10  | Baseline discrepancy was traced to missing BiLSTM input lengths during inference                                                                               | Use length-aware inference consistently                                                                            |
| 11  | Corrected INTER_AREA evaluation reproduced the original validation profile                                                                                     | Accept 7.7934% CER and 26.9213% WER as the reproducible validation reference                                       |
| 12  | Inference-time CLAHE increased both CER and WER                                                                                                                | Retain INTER_AREA preprocessing for the current checkpoint                                                         |
| 13  | Sample-level analysis found 386 CER-degraded samples compared with 164 improved samples under CLAHE                                                            | Retain INTER_AREA and investigate targeted handwriting conditions before considering further preprocessing changes |
| 14  | CLAHE worsened mean CER across all four reference-length quartiles and four of five baseline-difficulty groups; the High group showed only a small improvement | Retain INTER_AREA; investigate the difficult-sample subgroup before considering targeted preprocessing             |
| 15  | Original image width remained negatively associated                                                                                                            |                                                                                                                    |

with recognition errors after controlling for reference
length. Partial Spearman correlations were -0.246431
for CER and -0.156123 for WER. These exploratory
associations do not establish causation. | |

### 20.1 Important Principle

A preprocessing method should not be accepted simply because the resulting image looks clearer to a human.

The final decision must be based on measurable recognition performance.

## 21. 📍 Current Project Status

SHIE is the active development focus within SUTRAYA. The core line-recognition pipeline and the first round of validation analysis are implemented; broader SUTRAYA product capabilities remain planned work.

### 21.1 Completed Activities

- Project concept and scope selection.
- Python and GPU environment setup.
- IAM dataset export and vocabulary construction.
- CNN–BiLSTM–CTC model development and training.
- Tensor-shape and CTC feasibility audits.
- Validation profiling and character-confusion analysis.
- Forced alignment and original-image character crop analysis.
- Visual preprocessing comparison and quantitative CLAHE evaluation.
- Corrected inference-length handling and reproducible CLAHE evaluation.
- Sample-level CLAHE impact analysis across all 976 validation samples.
- Validation difficulty and preprocessing impact analysis across 976 validation samples.
- Reference-length-controlled image difficulty analysis.
- Partial Spearman correlation analysis.
- Benjamini-Hochberg FDR correction.
- CER/WER validation correction for error rates above 100%.

### 21.2 Current Development State

- **Current model:** CNN + BiLSTM + CTC.
- **Dataset:** IAM handwritten English lines.
- **Best recorded checkpoint:** Epoch 13 (`checkpoints/shie/best_model.pth`).
- **Current preprocessing baseline:** INTER_AREA.
- **Inference implementation:** Length-aware BiLSTM inference.
- **Validation baseline:** 7.7934% CER and 26.9213% WER.
- **Latest completed experiment:** Reference-Length-Controlled Image Difficulty Analysis.
- **Current preprocessing decision:** Retain INTER_AREA for the existing checkpoint.
- **Next research priority:** Character Spatial Resolution Analysis.

### 21.3 Current Performance Reference

The corrected validation evaluation established a reproducible performance baseline.

| Evaluation Condition          |     CER |      WER |
| ----------------------------- | ------: | -------: |
| Original validation profile   | 7.7934% | 26.9213% |
| Corrected INTER_AREA baseline | 7.7934% | 26.9213% |
| Corrected CLAHE inference     | 8.9961% | 29.8876% |

The corrected INTER_AREA evaluation matches the original validation profile.

Therefore, the current reproducible validation reference is:

- **CER:** 7.7934%
- **WER:** 26.9213%

These are validation results, not independent test-set results.

The corrected sample-level analysis found a mean CER of 7.9410% for INTER_AREA and 9.3940% for CLAHE. These are macro-averaged sample-level measurements and must not be confused with the aggregate micro-averaged CER values.

## 22. Pending Work and Future Research

---

The next phase should focus on understanding recognition errors and improving the model systematically.

### 22.1 Immediate Priority: Baseline Reconciliation

Compare the evaluation implementations used in:

profile_validation.py

evaluate_clahe.py

Investigate:

Data-loader configuration.

Image preprocessing.

Sample ordering.

Decoder behavior.

Input-length handling.

`CER` and `WER` calculation.

Reference text normalization.

The objective is to establish a reproducible validation baseline.

### Investigation Finding — Inconsistent BiLSTM Inference

During the investigation of the difference between the original validation profiler and the CLAHE experiment, an inference inconsistency was identified.

**Root cause:**

- `profile_validation.py` passed `input_lengths` to `SHIEModel.forward()`.
- `evaluate_clahe.py` initially called the model without `input_lengths`.
- Without sequence lengths, the BiLSTM processed padded timesteps as part of the sequence.
- Although the CTC decoder truncated predictions using valid input lengths, this could not reverse the influence of padded timesteps on the BiLSTM output.

**Correction:**

The CLAHE evaluation script was updated to pass the actual sequence lengths:

```python
logits = model(
    images,
    input_lengths=input_lengths
)
```

**Impact:**

The earlier CLAHE comparison is considered preliminary because its inference procedure differed from the original validation profiler. Both INTER_AREA and CLAHE conditions must be rerun using length-aware inference before drawing conclusions.

No model architecture, checkpoint, training configuration, or dataset split was changed during this investigation.

#### Investigation Resolution

The source-code investigation identified that `evaluate_clahe.py` was not passing actual input lengths to the BiLSTM model.

The inference implementation was corrected to pass `input_lengths`.

After rerunning the experiment:

- The INTER_AREA baseline reproduced the original validation CER of 7.7934%.
- The INTER_AREA baseline reproduced the original validation WER of 26.9213%.
- The baseline discrepancy was successfully resolved.

**Status:** Resolved.

The corrected CLAHE experiment is documented in Section 19.11.

### 22.2 Validation Difficulty and CLAHE Impact Analysis — Completed

Analysed all 976 validation samples using reference-length quartiles and baseline CER difficulty groups.

The analysis found that CLAHE worsened mean CER across all four reference-length groups and four of five baseline-difficulty groups. The High group showed a small improvement, but its 53 samples are insufficient to justify changing preprocessing.

**Decision:** Retain INTER_AREA.

**Next investigation:** Examine the individual high-difficulty samples and inspect their original IAM images to identify possible visual patterns associated with recognition errors.

### 22.3 Character Confusion Investigation

Prioritize:

a → o

u → n

o → a

r → s

m → n

The objective is to understand whether the errors are caused by visual ambiguity, insufficient context, image quality or model limitations.

### 22.4 Training-Time Augmentation

Future experiments may investigate:

Controlled contrast variation.

Brightness variation.

Mild geometric transformations.

Stroke thickness variation.

Image degradation simulation.

These should be introduced one at a time and evaluated using the validation split.

### 22.5 Model Improvements

Possible future research directions include:

`CNN` architecture improvements.

Sequence modeling improvements.

Alternative decoding methods.

Language-model-assisted decoding.

Better handling of long sequences.

Improved training strategies.

Any architectural modification must be supported by an experimental hypothesis and controlled evaluation.

### 22.6 Independent Test Evaluation

Once model development and validation-based decisions are complete, the test split should be evaluated independently.

The test set should remain untouched until the evaluation protocol is finalized.

## 23. 🧾 Experiment Documentation Protocol

Every experiment must have a unique ID and a reproducible record. The record should distinguish measured results from interpretation and hypotheses.

### 23.1 Required Experiment Record

Each experiment should document:

1. Experiment ID and title.
2. Date and research question.
3. Hypothesis and objective.
4. Dataset and split used.
5. Model, checkpoint and hardware.
6. Configuration and parameters.
7. Variables changed and variables held constant.
8. Implementation details and command used.
9. Results, observations and interpretation.
10. Limitations, conclusion and next research direction.
11. Paths to source code, logs, CSV/JSON outputs and visualizations.

### 23.2 Reproducibility Checklist

- [ ] Preserve the experiment source code.
- [ ] Preserve configuration and checkpoint identifiers.
- [ ] Record random seeds and dataset version where applicable.
- [ ] Save terminal logs and machine-readable results.
- [ ] Record negative results as carefully as positive results.
- [ ] Do not use the test split to tune development decisions.

## 24. Important Research Notes

---

### 24.1 Validation and Test Data Separation

Validation results are used during development.

Test results are reserved for independent evaluation.

Repeatedly tuning the model using test results would weaken the reliability of the final evaluation.

### 24.2 Visual Quality Is Not Recognition Accuracy

An image that looks clearer does not necessarily contain more useful information for a neural network.

All preprocessing decisions must be quantitatively evaluated.

### 24.3 Training and Inference Preprocessing Must Be Consistent

A model learns from the input distribution presented during training.

Changing preprocessing only during inference can introduce a distribution mismatch.

The `CLAHE` experiment demonstrated this risk for the evaluated configuration.

### 24.4 Aggregate Metrics Are Not Sufficient

`CER` and `WER` provide overall performance measurements.

However, they do not explain every recognition failure.

Character-level confusion analysis, sample-level analysis and visual inspection are necessary to understand model behavior.

### 24.5 Research Claims Must Match the Evidence

We must distinguish between:

Implemented features.

Experimentally verified capabilities.

Preliminary observations.

Hypotheses.

Future development plans.

This distinction is important for technical credibility and academic reporting.

## 25. Final Development Summary

---

SUTRAYA began as an exploration of an AI-based document and knowledge management platform.

The project direction was refined into a broader personal knowledge system with handwriting recognition as one of its central capabilities.

The first major technical subsystem, SHIE, has progressed from environment setup and dataset preparation to model architecture development, training, validation, error analysis and preprocessing experimentation.

The current SHIE implementation uses a `CNN`-`BiLSTM`-`CTC` architecture trained on the IAM handwritten English dataset.

The dataset preparation, vocabulary construction, `CTC` feasibility checks, model training and several validation analysis stages have been completed.

The best recorded checkpoint is from epoch 13.

The initial validation profile reported `CER` of 7.7934% and `WER` of 26.9213%.

Subsequent research investigated character confusions, forced alignment, difficult character crops and alternative image preprocessing methods.

The quantitative `CLAHE` experiment found that the evaluated inference-time `CLAHE` configuration increased both `CER` and `WER` compared with the `INTER_AREA` baseline.

Therefore, `INTER_AREA` remains the current preprocessing baseline.

The immediate research priority is to reconcile the small discrepancy between validation evaluation runs and then continue with sample-level error analysis.

SUTRAYA is still under active development. The current results represent progress on the SHIE handwritten English line-recognition subsystem, not completion of the entire SUTRAYA product.

The central objective remains to build a reliable, independently developed handwriting intelligence engine that can serve as the foundation for SUTRAYA's larger document understanding platform.

---

## 🛠️ Documentation Maintenance

This README is the evolving technical record of SUTRAYA. Update it whenever a significant architecture change, training run, evaluation, error analysis or experiment is completed. Keep detailed experiment outputs in their corresponding `experiments/` directories and link them from the relevant experiment record.

**Last updated:** 6 December 2026
**Current focus:** SHIE validation reproducibility and sample-level error analysis.
