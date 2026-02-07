\# Egyptian Arabic Chatbot  

\### SFT vs DPO Alignment • FastAPI • Docker • LoRA • QLoRA



A production-ready Egyptian Arabic conversational AI system built using

parameter-efficient fine-tuning (LoRA) and preference alignment (DPO),

deployed as a scalable REST API.



This project demonstrates the full lifecycle of modern LLM development:

training, alignment, evaluation, deployment, and reproducibility.



---



\## Key Features



\- Fine-tuned on Egyptian and Modern Standard Arabic datasets

\- Aligned using Direct Preference Optimization (DPO)

\- Parameter-efficient training with QLoRA (4-bit NF4)

\- RESTful API using FastAPI

\- GPU-ready Docker deployment

\- Switchable SFT/DPO inference

\- Manual and structured evaluation pipeline

\- Reproducible training and inference setup



---



\## System Architecture



Base Model (Nile-Chat-4B)

↓

QLoRA (4-bit)

↓

Supervised Fine-Tuning (SFT)

↓

Style Booster

↓

Direct Preference Optimization (DPO)

↓

FastAPI Service

↓

Docker Deployment





---



\## Base Model



This system is built on:



MBZUAI-Paris/Nile-Chat-4B





A high-quality Arabic conversational foundation model.



Adapters are trained and loaded using the PEFT framework.



---



\## Training Pipeline



\### Parameter-Efficient Setup



\- Quantization: 4-bit NF4 (QLoRA)

\- Compute dtype: FP16

\- Double quantization: Enabled



\### LoRA Configuration



| Parameter | Value |

|-----------|--------|

| Rank (r)  | 16 |

| Alpha     | 32 |

| Dropout   | 0.05 |

| Target    | q\_proj, k\_proj, v\_proj, o\_proj, gate\_proj, up\_proj, down\_proj |



\### Optimization



\- Optimizer: paged\_adamw\_8bit

\- Scheduler: Cosine

\- Learning rate: 4e-5 (SFT), 2e-5 (Boost/DPO)



\### Datasets



| Dataset | Purpose |

|---------|----------|

| Arabic Aya | Instruction tuning |

| CIDAR | Cultural alignment |

| Egyptian Dialogue | Dialect modeling |



---



\## Alignment with DPO



After SFT, the model is further aligned using

Direct Preference Optimization (DPO).



DPO optimizes model behavior based on preferred vs rejected responses,

improving:



\- Politeness

\- Naturalness

\- Safety

\- Instruction following

\- Dialect consistency



---



\## Evaluation



Manual qualitative evaluation was conducted on 20+ prompts covering:



\- Academic coaching

\- Technical explanations

\- Safety handling

\- Reasoning tasks

\- Creative writing

\- Hallucination detection



Results are available in:



eval/results.jsonl





\### Observed Improvements



| Metric | SFT | DPO |

|--------|-----|-----|

| Fluency | Medium | High |

| Egyptian Tone | Medium | High |

| Alignment | Medium | High |

| Conciseness | Medium | High |

| Hallucination | High | High |



DPO significantly improves tone and alignment but does not fully

eliminate factual hallucinations.



---



\## API Interface



\### Health Check



GET /health





Response:

```json

{"status":"ok"}

Text Generation

POST /generate

Request:



{

&nbsp; "prompt": "أنا متوتر قبل الامتحان",

&nbsp; "model": "dpo",

&nbsp; "max\_tokens": 120

}

Response:



{

&nbsp; "model": "dpo",

&nbsp; "response": "بص يا صاحبي..."

}

Supported models:



sft



dpo



Local Development

Install

pip install -r requirements.txt

Run Server

uvicorn app.main:app --reload

Swagger UI:



http://localhost:8000/docs

Docker Deployment (GPU)

Build

docker build -t egyptian-llm -f docker/Dockerfile .

Run

docker run --gpus all -p 8000:8000 egyptian-llm

Project Structure

app/        → API and inference engine

adapters/   → LoRA adapters (SFT/DPO)

configs/    → System configuration

eval/       → Evaluation data

docker/     → Container setup

Known Limitations

Hallucinations on historical and medical queries



No retrieval grounding (RAG)



CPU inference is slow



No automatic evaluation metrics



Roadmap

Retrieval-Augmented Generation (RAG)



Automatic benchmarking



Safety classification layer



Multi-dialect support



Streaming responses



Authentication layer



Technical Stack

PyTorch



Transformers



PEFT



BitsAndBytes



FastAPI



Docker



YAML



Pydantic



Author

Mohamed Foda

AI Engineering Student

Specialized in LLM Training, Alignment, and Deployment



License

Apache License 2.0





---



If you want, next I can help you write:



\- GitHub repo description

\- CV bullet

\- LinkedIn post

\- Interview explanation



