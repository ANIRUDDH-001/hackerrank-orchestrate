# HackerRank Orchestrate

Starter repository for the **HackerRank Orchestrate** hackathon.

This repo contains a terminal-based support triage agent that works across three product ecosystems using only the bundled support corpus:

- HackerRank
- Claude
- Visa

Read [problem_statement.md](./problem_statement.md) for the challenge contract and [evalutation_criteria.md](./evalutation_criteria.md) for the scoring rubric.

## System Architecture

### 1. Use Case Diagram
```mermaid
flowchart LR
    User([User])
    HumanAgent([Human Support Agent])
    
    subgraph System[Support Triage Agent]
        Submit[Submit Ticket]
        Classify[Classify & Parse Intent]
        RouteL1[L1 Routing]
        Retrieve[Retrieve Documentation]
        RouteL2[L2 Routing / Answerability]
        Reply[Generate Automated Reply]
    end
    
    User --> Submit
    Submit --> Classify
    Classify --> RouteL1
    RouteL1 -- Escalate --> HumanAgent
    RouteL1 -- Proceed --> Retrieve
    Retrieve --> RouteL2
    RouteL2 -- Escalate --> HumanAgent
    RouteL2 -- Proceed --> Reply
    Reply --> User
```

### 2. High-Level Architecture
```mermaid
flowchart TD
    Input[support_issues.csv] --> Main[main.py Orchestrator]
    
    subgraph Corpus[Corpus Module]
        Loader[Document Loader]
        Chunker[Text Chunker]
        Index[BM25 Index]
        Loader --> Chunker --> Index
    end
    
    subgraph Agent[Agent Module]
        Classifier[Classifier]
        Router[Router]
        Retriever[Retriever]
        Responder[Responder]
    end
    
    Main --> Corpus
    Main --> Agent
    Agent --> Output[output.csv]
```

### 3. Pipeline Data Flow (Low-Level Orchestration)
```mermaid
sequenceDiagram
    participant Main as pipeline.process_ticket
    participant Classifier as agent.classifier
    participant Intent as agent.intent
    participant Router as agent.router
    participant Retriever as agent.retriever
    participant Answer as agent.answerability
    participant Responder as agent.responder
    participant Valid as agent.validator

    Main->>Classifier: classify_ticket()
    Classifier-->>Main: ClassificationResult
    Main->>Intent: normalize_ticket_intent()
    Intent-->>Main: Updated ClassificationResult
    Main->>Router: route_ticket(retrieval_attempted=False)
    alt Escalate Immediately
        Router-->>Main: ESCALATE (e.g., malicious)
    else Proceed
        Main->>Retriever: retrieve(query, domain)
        Retriever-->>Main: Top 3 Chunks
        Main->>Router: route_ticket(retrieval_attempted=True)
        Main->>Answer: assess_answerability()
        alt Not Answerable
            Answer-->>Main: False (ESCALATE)
        else Answerable
            Main->>Responder: generate_response()
            Responder-->>Main: Draft Reply
            Main->>Valid: validate_grounded_response()
            Valid-->>Main: Verified Reply
        end
    end
```

### 4. Corpus & Indexing System (Low-Level)
```mermaid
flowchart TD
    subgraph Data[data/ Directory]
        MD[Markdown Files]
    end
    
    subgraph loader.py
        Frontmatter[python-frontmatter]
        RegexClean[Regex Markdown Stripper]
    end
    
    subgraph chunker.py
        GreedySplit[Greedy Split on newline]
        TokenCount[~300 Word Chunks]
        Overlap[~50 Word Overlap]
    end
    
    subgraph index.py
        BM25[BM25Okapi Index]
        Cache[.pkl disk cache]
    end
    
    MD --> Frontmatter
    Frontmatter --> RegexClean
    RegexClean --> GreedySplit
    GreedySplit --> TokenCount
    TokenCount --> Overlap
    Overlap --> BM25
    BM25 --> Cache
```

### 5. LLM Integration & APIs (Low-Level)
```mermaid
flowchart LR
    Client[agent.llm_client]
    Service[agent.llm_service]
    
    subgraph LiveMode[Live LLM Execution]
        GroqAPI[Groq API via Python SDK]
        Model1[openai/gpt-oss-120b]
        Model2[llama-3.3-70b-versatile]
        Model3[qwen/qwen3-32b]
        
        GroqAPI --> Model1
        Model1 -- Fallback --> Model2
        Model2 -- Fallback --> Model3
    end
    
    subgraph OfflineMode[Offline Fallback]
        RegexMatch[Regex / Keyword Matching]
        SentRank[Sentence Overlap Ranking]
    end
    
    Client --> Service
    Service -- SENTINEL_LLM_PROVIDER=groq --> LiveMode
    Service -- SENTINEL_LLM_PROVIDER=offline --> OfflineMode
```

## Repository Layout

```text
.
├── AGENTS.md
├── problem_statement.md
├── evalutation_criteria.md
├── README.md
├── code/
│   ├── main.py
│   ├── generate_output.py
│   ├── run_agent.py
│   ├── agent/
│   ├── corpus/
│   └── tests/
├── data/
├── support_issues/
│   ├── sample_support_issues.csv
│   ├── support_issues.csv
│   └── output.csv
└── support_tickets/        # legacy compatibility inputs only
```

## Submission Contract

The canonical evaluator paths are:

- input: `support_issues/support_issues.csv`
- output: `support_issues/output.csv`

The production entrypoint is:

```bash
python code/main.py
```

`support_tickets/` is retained only as a temporary compatibility path for local legacy workflows. It is not the documented submission contract.

## Scripts

- `python code/main.py`: canonical submission entrypoint
- `python code/generate_output.py`: compatibility alias that delegates to `main.py`
- `python code/run_agent.py`: mock-only local helper; not part of the submission path

## Submission Files

Upload:

1. your `code/` directory as a zip
2. `support_issues/output.csv`
3. the shared `log.txt` transcript described in `AGENTS.md`

Do not upload local virtualenvs, caches, `.env`, or the `data/` corpus.

## Chat Transcript Logging

The shared transcript file lives outside the repo:

- macOS / Linux: `$HOME/hackerrank_orchestrate/log.txt`
- Windows: `%USERPROFILE%\\hackerrank_orchestrate\\log.txt`

Modern AGENTS-aware coding tools should append every conversation turn there automatically.
