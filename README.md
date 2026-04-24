# 🇪🇬 Egyptian Arabic Chatbot

> **SFT vs DPO Alignment · FastAPI · Docker · LoRA · QLoRA**

A production-ready Egyptian Arabic conversational AI system built using parameter-efficient fine-tuning (LoRA) and preference alignment (DPO), deployed as a scalable REST API.

This project demonstrates the full lifecycle of modern LLM development: **training → alignment → evaluation → deployment → reproducibility**.

---

## Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Base Model](#base-model)
- [Training Pipeline](#training-pipeline)
- [Alignment with DPO](#alignment-with-dpo)
- [Evaluation](#evaluation)
- [API Reference](#api-reference)
- [Local Development](#local-development)
- [Docker Deployment](#docker-deployment)
- [Project Structure](#project-structure)
- [Known Limitations](#known-limitations)
- [Roadmap](#roadmap)
- [Tech Stack](#tech-stack)
- [License](#license)

---

## Overview

This system fine-tunes an Arabic foundation model on Egyptian dialect data and aligns it using Direct Preference Optimization (DPO) to produce more natural, polite, and culturally accurate responses. It is served via a production-ready FastAPI backend and containerized with GPU-enabled Docker.

---

## Key Features

| Feature | Description |
|---|---|
| 🗣️ Dialect Modeling | Fine-tuned on Egyptian and Modern Standard Arabic datasets |
| 🎯 Preference Alignment | DPO-aligned for improved tone, safety, and instruction following |
| ⚡ Efficient Training | QLoRA (4-bit NF4) for low-resource GPU training |
| 🚀 REST API | Clean FastAPI interface with Swagger documentation |
| 🐳 Containerized | GPU-ready Docker deployment |
| 🔀 Switchable Inference | Toggle between SFT and DPO model variants at runtime |
| 📊 Evaluation Pipeline | Manual and structured evaluation over 20+ prompts |
| 🔁 Reproducible | Fully reproducible training and inference setup |

---

## System Architecture

```
Base Model (Nile-Chat-4B)
        │
        ▼
  QLoRA (4-bit NF4)
        │
        ▼
Supervised Fine-Tuning (SFT)
        │
        ▼
   Style Booster
        │
        ▼
Direct Preference Optimization (DPO)
        │
        ▼
   FastAPI Service
        │
        ▼
  Docker Deployment
```

---

## Base Model

This system is built on top of:

**[`MBZUAI-Paris/Nile-Chat-4B`](https://huggingface.co/MBZUAI-Paris/Nile-Chat-4B)**

A high-quality Arabic conversational foundation model. Adapters are trained and loaded using the [PEFT](https://github.com/huggingface/peft) framework.

---

## Training Pipeline

### Quantization Setup

| Parameter | Value |
|---|---|
| Quantization | 4-bit NF4 (QLoRA) |
| Compute dtype | FP16 |
| Double quantization | Enabled |

### LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (`r`) | 16 |
| Alpha | 32 |
| Dropout | 0.05 |
| Target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |

### Optimization

| Parameter | Value |
|---|---|
| Optimizer | `paged_adamw_8bit` |
| Scheduler | Cosine |
| Learning rate (SFT) | `4e-5` |
| Learning rate (Boost / DPO) | `2e-5` |

### Datasets

| Dataset | Purpose |
|---|---|
| Arabic Aya | Instruction tuning |
| CIDAR | Cultural alignment |
| Egyptian Dialogue | Dialect modeling |

---

## Alignment with DPO

After SFT, the model is further aligned using **Direct Preference Optimization (DPO)**, which optimizes model behavior based on preferred vs. rejected response pairs.

DPO improves the following dimensions:

- ✅ Politeness
- ✅ Naturalness
- ✅ Safety
- ✅ Instruction following
- ✅ Dialect consistency

---

## Evaluation

Manual qualitative evaluation was conducted on **20+ prompts** covering:

- Academic coaching
- Technical explanations
- Safety handling
- Reasoning tasks
- Creative writing
- Hallucination detection

Results are stored in [`eval/results.jsonl`](eval/results.jsonl).

### SFT vs DPO — Observed Improvements

| Metric | SFT | DPO |
|---|---|---|
| Fluency | 🟡 Medium | 🟢 High |
| Egyptian Tone | 🟡 Medium | 🟢 High |
| Alignment | 🟡 Medium | 🟢 High |
| Conciseness | 🟡 Medium | 🟢 High |
| Hallucination Resistance | 🟢 High | 🟢 High |

> **Note:** DPO significantly improves tone and alignment but does not fully eliminate factual hallucinations.

---

## API Reference

### Health Check

```http
GET /health
```

**Response:**
```json
{ "status": "ok" }
```

---

### Generate Text

```http
POST /generate
```

**Request body:**
```json
{
  "prompt": "أنا متوتر قبل الامتحان",
  "model": "dpo",
  "max_tokens": 120
}
```

**Response:**
```json
{
  "model": "dpo",
  "response": "بص يا صاحبي..."
}
```

**Supported `model` values:**

| Value | Description |
|---|---|
| `sft` | Supervised fine-tuned model |
| `dpo` | DPO-aligned model (recommended) |

Interactive docs available at: **[`http://localhost:8000/docs`](http://localhost:8000/docs)**

---

## Local Development

### Install dependencies

```bash
pip install -r requirements.txt
```

### Run the development server

```bash
uvicorn app.main:app --reload
```

---

## Docker Deployment

GPU-accelerated deployment via Docker.

### Build the image

```bash
docker build -t egyptian-llm -f docker/Dockerfile .
```

### Run the container

```bash
docker run --gpus all -p 8000:8000 egyptian-llm
```

---

## Project Structure

```
.
├── app/          # API server and inference engine
├── adapters/     # Trained LoRA adapters (SFT & DPO)
├── configs/      # YAML system configuration
├── eval/         # Evaluation prompts and results
└── docker/       # Dockerfile and container setup
```

---

## Known Limitations

- ⚠️ Hallucinations on historical and medical queries
- ⚠️ No retrieval grounding (RAG not yet integrated)
- ⚠️ CPU inference is significantly slower
- ⚠️ No automatic evaluation metrics (BLEU, BERTScore, etc.)

---

## Roadmap

- [ ] Retrieval-Augmented Generation (RAG)
- [ ] Automatic benchmarking (BLEU / BERTScore / Arabic-specific metrics)
- [ ] Safety classification layer
- [ ] Multi-dialect support
- [ ] Streaming responses
- [ ] Authentication layer

---

## Tech Stack

![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat&logo=pytorch&logoColor=white)
![HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat&logo=huggingface&logoColor=black)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat&logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=flat&logo=docker&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)

| Library | Role |
|---|---|
| PyTorch | Deep learning backend |
| Transformers | Model loading and generation |
| PEFT | LoRA / QLoRA adapter training |
| BitsAndBytes | 4-bit quantization |
| FastAPI | REST API framework |
| Docker | Containerized deployment |
| Pydantic | Request/response validation |
| YAML | System configuration |

---

## Author

**Mohamed Foda**
AI Engineering Student · Specialized in LLM Training, Alignment, and Deployment

---

## License

This project is licensed under the **Apache License 2.0**. See [`LICENSE`](LICENSE) for details.
