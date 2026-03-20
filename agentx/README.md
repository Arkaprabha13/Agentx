<p align="center">
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/FastAPI-0.110+-009688?style=for-the-badge&logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/LangGraph-Orchestrator-FF6F00?style=for-the-badge&logo=langchain&logoColor=white" alt="LangGraph">
  <img src="https://img.shields.io/badge/Groq-LPU%20Inference-F55036?style=for-the-badge&logo=groq&logoColor=white" alt="Groq">
  <img src="https://img.shields.io/badge/FAISS-Vector%20Memory-3B5998?style=for-the-badge&logo=meta&logoColor=white" alt="FAISS">
  <img src="https://img.shields.io/badge/License-MIT-green?style=for-the-badge" alt="License">
  <img src="https://img.shields.io/badge/Cost-$0%20to%20Run-brightgreen?style=for-the-badge" alt="Zero Cost">
</p>

<h1 align="center">🤖 AgentX</h1>
<h3 align="center">Production-Grade Multi-Agent Collaboration Framework for Legal Intelligence</h3>

<p align="center">
  <em>Route complex legal tasks to specialised AI agents through a LangGraph state-machine, <br>
  powered by Groq's LPU inference engine — 100% free, blazing-fast, and production-ready.</em>
</p>

---

## 🎯 What is AgentX?

**AgentX** is a modular, multi-agent orchestration framework purpose-built for the legal domain. It routes legal tasks — contract review, risk analysis, regulatory compliance — to specialised AI agents through a **LangGraph state-machine workflow**, exposing everything via a **FastAPI REST API** with a real-time dashboard.

> **Zero OpenAI dependency. Zero cost. Enterprise-grade architecture.**

### Why AgentX Matters

| Challenge | AgentX Solution |
|-----------|----------------|
| Legal review takes hours per document | AI agents deliver structured analysis in **< 3 seconds** |
| OpenAI APIs cost $20+/month minimum | Uses **Groq's free LPU tier** — $0 inference |
| Monolithic AI apps are hard to extend | **Plug-and-play agent architecture** — add new agents in minutes |
| No traceability for AI decisions | **Full execution logs** with timestamped workflow stages |
| Context lost between interactions | **FAISS vector memory** for semantic retrieval across sessions |

---

## 💼 High-Value Business Use Cases

<table>
<tr>
<td width="33%">

### 📋 Contract Review
Automated clause-by-clause analysis of NDAs, MSAs, SLAs, and employment agreements. Identifies missing standard clauses, flags ambiguous language, and provides risk assessments.

</td>
<td width="33%">

### ⚠️ Risk Analysis
Comprehensive legal risk identification with severity scoring (1-10 scale). Covers regulatory, contractual, litigation, and compliance risks with concrete mitigation strategies.

</td>
<td width="33%">

### 🏛️ Compliance Analysis
Multi-framework regulatory compliance checking: GDPR, HIPAA, SOX, PCI-DSS, CCPA, AML/KYC. Returns structured pass/fail verdicts with remediation steps and an overall compliance score.

</td>
</tr>
</table>

**Target Industries:** Law firms, RegTech, FinTech compliance teams, corporate legal departments, insurance underwriting, real estate transactions.

---

## 🏗️ Architecture

```mermaid
graph LR
    A[Client / Dashboard] -->|REST API| B[FastAPI Server]
    B -->|TaskRequest| C[LangGraph Orchestrator]
    C -->|route_task| D{Agent Router}
    D -->|contract_review| E[Contract Agent]
    D -->|risk_analysis| F[Risk Agent]
    D -->|compliance| G[Compliance Agent]
    E & F & G -->|ChatGroq| H[Groq LPU Cloud]
    C -->|save_memory| I[(Memory Store)]
    I -->|dict| J[In-Memory Dict]
    I -->|faiss| K[FAISS Vector Index]
    C -->|finalise| L[AgentResponse]
    L -->|JSON| A

    style H fill:#F55036,stroke:#333,color:#fff
    style C fill:#FF6F00,stroke:#333,color:#fff
    style B fill:#009688,stroke:#333,color:#fff
```

### LangGraph Workflow

```
[route_task] ──condition──► [process_task] ──► [save_memory] ──► [finalise] ──► END
     │                                                              ▲
     └─── (no agent found) ────► skip ──────────────────────────────┘
```

Each task flows through a **4-node state graph** with conditional routing, ensuring graceful degradation when agents are unavailable.

---

## 🛠️ Technical Stack

Every component is **100% free** and open-source. No paid APIs, no vendor lock-in.

| Layer | Technology | Why |
|-------|-----------|-----|
| **LLM Inference** | [Groq](https://console.groq.com) (ChatGroq) | Free LPU tier, ~10x faster than GPU inference, OpenAI-compatible API |
| **Model** | `qwen/qwen3-32b` | 32B parameter model with strong legal reasoning, free on Groq |
| **Orchestration** | [LangGraph](https://langchain-ai.github.io/langgraph/) | First-class state machines for agentic workflows, conditional routing |
| **Agent Framework** | [LangChain](https://www.langchain.com/) | Standardised LLM interface, prompt management, chain composition |
| **API Layer** | [FastAPI](https://fastapi.tiangolo.com/) | Async-native, auto-generated OpenAPI docs, Pydantic validation |
| **Vector Memory** | [FAISS](https://github.com/facebookresearch/faiss) | Meta's billion-scale similarity search, zero-cost, runs locally |
| **Embeddings** | [Sentence-Transformers](https://www.sbert.net/) | Free, local embedding models (all-MiniLM-L6-v2) |
| **Configuration** | [Pydantic Settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/) | Type-safe env vars, `.env` file support, validation |
| **Testing** | [Pytest](https://pytest.org/) + [httpx](https://www.python-httpx.org/) | Async test client, fixtures, 40+ automated tests |
| **Frontend** | Vanilla HTML/CSS/JS | Zero build step, dark-mode GitHub-inspired dashboard |
| **Deployment** | [Render](https://render.com/) / [Railway](https://railway.app/) | Free-tier hosting with auto-deploy from GitHub |

---

## 📁 Project Structure

```
agentx/
├── main.py                    # FastAPI app, endpoints, lifespan, static serving
├── .env                       # GROQ_API_KEY (user-provided)
├── requirements.txt           # All Python dependencies
├── Dockerfile                 # Production container image
├── Procfile                   # Railway / Heroku start command
├── render.yaml                # Render Blueprint (one-click deploy)
│
├── agents/
│   ├── __init__.py
│   ├── base.py                # LegalAgent ABC — ChatGroq, invoke_llm, memory
│   ├── specialized.py         # ContractReviewAgent, RiskAnalysisAgent
│   └── compliance.py          # ComplianceAnalysisAgent (GDPR, HIPAA, SOX)
│
├── core/
│   ├── __init__.py
│   ├── config.py              # Centralized Settings (pydantic-settings)
│   ├── orchestrator.py        # LangGraph StateGraph (4-node workflow)
│   ├── agent_manager.py       # Agent registry & type-based lookup
│   ├── memory.py              # MemoryStore (dict) + FAISSMemoryStore (vector)
│   └── chunker.py             # Token-aware text splitter for Groq limits
│
├── models/
│   ├── __init__.py
│   └── schemas.py             # Pydantic models & enums (TaskRequest, AgentState, etc.)
│
├── static/
│   └── index.html             # Frontend dashboard (dark-mode SPA)
│
└── tests/
    ├── __init__.py
    ├── conftest.py             # Shared pytest fixtures
    ├── test_unit.py            # Schema, memory, manager, config tests
    ├── test_integration.py     # LangGraph workflow tests (mocked LLM)
    └── test_api.py             # FastAPI endpoint tests (httpx)
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10+ (3.12 recommended)
- A free [Groq API key](https://console.groq.com/keys)

### 1. Clone & Install

```bash
git clone https://github.com/YOUR_USERNAME/agentx.git
cd agentx

# Create virtual environment (conda or venv)
python -m venv .venv && .venv\Scripts\activate  # Windows
# python -m venv .venv && source .venv/bin/activate  # Linux/Mac

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
# Create .env file in the agentx/ directory
echo "GROQ_API_KEY=your-groq-api-key-here" > .env
```

### 3. Run the Server

```bash
python -m agentx.main
```

The server starts at:
- 🌐 **Dashboard:** [http://localhost:8000](http://localhost:8000)
- 📖 **Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
- ❤️ **Health Check:** [http://localhost:8000/health](http://localhost:8000/health)

---

## 📡 API Reference

### Submit a Legal Task

```bash
curl -X POST http://localhost:8000/tasks \
  -H "Content-Type: application/json" \
  -d '{
    "input_data": "This Non-Disclosure Agreement is entered into between Party A (Discloser) and Party B (Recipient). The Recipient agrees not to disclose any confidential information for a period of 5 years.",
    "agent_type": "contract_review"
  }'
```

**Response:**
```json
{
  "task_id": "a1b2c3d4-...",
  "output_data": "## Contract Analysis\n\n**Key Clauses Identified:**\n1. Confidentiality Obligation...\n2. Duration: 5 years...\n\n**Missing Clauses:**\n- Indemnification...\n\n**Risk Assessment:** Medium",
  "status": "completed",
  "errors": [],
  "execution_time_ms": 1847.32
}
```

### All Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/tasks` | Submit a legal task for agent processing |
| `GET` | `/tasks/{task_id}` | Retrieve result of a submitted task |
| `GET` | `/agents` | List all registered agents |
| `POST` | `/agents` | Register a new agent at runtime |
| `GET` | `/logs/{task_id}` | Retrieve execution logs for a task |
| `GET` | `/health` | Liveness probe |
| `GET` | `/` | Frontend dashboard |

### Agent Types

| Type | Value | Description |
|------|-------|-------------|
| Contract Review | `contract_review` | Clause analysis, missing clauses, risk assessment |
| Risk Analysis | `risk_analysis` | Risk scoring (1-10), mitigation strategies |
| Compliance | `compliance_analysis` | GDPR/HIPAA/SOX compliance, remediation steps |

---

## 🧪 Testing Guide

AgentX includes a **3-tier testing strategy** — all tests run offline with mocked LLM calls (no API key needed).

### Run All Tests

```bash
cd d:\EURON_PROJECT
python -m pytest agentx/tests/ -v
```

### Test Tiers

```bash
# Tier 1: Unit Tests — schemas, memory, agent manager, config
python -m pytest agentx/tests/test_unit.py -v

# Tier 2: Integration Tests — full LangGraph workflows (mocked LLM)
python -m pytest agentx/tests/test_integration.py -v

# Tier 3: API Tests — FastAPI endpoints via httpx
python -m pytest agentx/tests/test_api.py -v
```

### Legacy Test Scripts

```bash
python agentx/_smoke_test.py          # Import verification
python agentx/_integration_test.py    # Workflow integration
python agentx/_e2e.py                 # End-to-end (modules + FastAPI)
python agentx/_verify.py              # Full verification suite
```

---

## ☁️ Zero-Cost Deployment

### Option 1: Render (Recommended)

1. **Push to GitHub** — Push your `agentx/` directory to a GitHub repository

2. **Connect Render** — Go to [render.com](https://render.com), sign up free, click **New → Blueprint**

3. **Deploy** — Point to your repo. Render reads `render.yaml` automatically:
   ```yaml
   services:
     - type: web
       name: agentx
       runtime: python
       plan: free
       buildCommand: pip install -r requirements.txt
       startCommand: uvicorn agentx.main:app --host 0.0.0.0 --port $PORT
       healthCheckPath: /health
   ```

4. **Set Secret** — In the Render dashboard, add your `GROQ_API_KEY` environment variable

5. **Live** — Your API is live at `https://agentx-XXXX.onrender.com` 🎉

### Option 2: Railway

1. Sign up at [railway.app](https://railway.app) (free tier: 500 hours/month)
2. Connect your GitHub repo
3. Railway auto-detects the `Procfile`
4. Add `GROQ_API_KEY` in the Variables tab
5. Deploy — live URL provided automatically

### Option 3: Docker (Self-Host)

```bash
cd agentx
docker build -t agentx .
docker run -p 8000:8000 -e GROQ_API_KEY=your-key agentx
```

---

## 🔧 Extending AgentX

Adding a new agent type takes **4 simple steps**:

1. **Add enum** in `models/schemas.py`:
   ```python
   class AgentType(str, Enum):
       MY_NEW_TYPE = "my_new_type"
   ```

2. **Create agent** in `agents/`:
   ```python
   class MyNewAgent(LegalAgent):
       SYSTEM_PROMPT = "You are an expert in..."
       async def process_input(self, state): ...
   ```

3. **Register mapping** in `core/agent_manager.py`

4. **Bootstrap** in `main.py`

---

## 🔐 Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GROQ_API_KEY` | ✅ | — | Your Groq API key ([get one free](https://console.groq.com/keys)) |
| `GROQ_MODEL` | ❌ | `qwen/qwen3-32b` | Groq model identifier |
| `GROQ_TEMPERATURE` | ❌ | `0.2` | LLM sampling temperature |
| `GROQ_MAX_TOKENS` | ❌ | `8192` | Max output tokens |
| `MEMORY_BACKEND` | ❌ | `dict` | `dict` or `faiss` |
| `FAISS_INDEX_PATH` | ❌ | `./faiss_index` | Path for FAISS persistence |
| `PORT` | ❌ | `8000` | Server port |

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-agent`)
3. Write tests for your changes
4. Ensure all tests pass (`python -m pytest agentx/tests/ -v`)
5. Submit a Pull Request

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <strong>Built with ❤️ for the legal-tech community</strong><br>
  <em>Powered by Groq LPU • Orchestrated by LangGraph • Served by FastAPI</em>
</p>
