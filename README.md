# Cloud & AI Operations

## Slides

| Topic | Slides |
|---|---|
| The AI world, for Ops and Infra engineers | [ai-for-ops.pdf](slides/ai-for-ops.pdf) |
| Model serving: from model to production | [model-serving.pdf](slides/model-serving.pdf) |

## Labs

On your Ubuntu VM (4 CPU, 16 GB RAM, no GPU needed), get everything once:

```bash
git clone https://github.com/nagcloudlab/cloud-ai-ops.git
```

Then open each lab's `index.html` in a browser and follow it step by step. Already cloned? Run `git pull` inside `cloud-ai-ops`.

Do the labs in order. Labs 1 to 4 share one project folder, `nbank-fraud`, which you create next to `cloud-ai-ops`.

### AI for Ops

| Lab | Model | What you do |
|---|---|---|
| [Lab 0](labs/ai-for-ops) | LLM | Five examples on your own VM with Ollama: no memory, memory, no facts, RAG, an agent |

### Model serving

| Lab | Model | What you do |
|---|---|---|
| [Lab 1](labs/model-serving/lab-1-build-model) | Classification | Build and train a fraud model |
| [Lab 2](labs/model-serving/lab-2-run-with-script) | Classification | Run it with a script |
| [Lab 3](labs/model-serving/lab-3-serve-with-fastapi) | Classification | Serve it as an API |
| [Lab 4](labs/model-serving/lab-4-use-model-server) | Classification | Serve it with a model server |

All examples use synthetic data.
