# Reproduce the stronger-model extension

The original experiment is frozen in `config.json`, `requirements-lock.txt` and `results/`. The extension uses `strong_config.json`, `requirements-strong-lock.txt` and `results/strong_models/`. Public weights are excluded from the submission archive. `PLAN.md` remains the supplied plan; `STRONG-MODELS-PROTOCOL.md` records the additional candidate shortlist before its evaluation.

## Replay the integrated results

From the project folder, with the original requirements installed:

```sh
python -m unittest discover -s tests -v
python -m evaluation.cli integrated-report
```

This command uses recorded rankings and timings. It makes no judge calls, downloads no weights, and regenerates `comparison/integrated_strong_models/` and `results/integrated/`. Original evidence, including both annotation sets and the earlier 110-query comparison, remains separate.

## Measure again on Apple GPU

Use Python 3.11 in a separate environment for the stronger runtime:

```sh
python3.11 -m venv .venv-strong
source .venv-strong/bin/activate
python -m pip install -r requirements-strong-lock.txt
python -m evaluation.download_strong --model-dir models
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=1
python -m evaluation.strong_benchmark --models qwen4_mps jina5_mps --model-dir models
```

Exact source revisions and file checksums are in `results/strong_models/checkpoints.json`. Per-run configuration snapshots are in `results/strong_models/configurations/`.

Jina supplies custom Python code. Review the pinned `custom_st.py` and `modeling_jina_embeddings_v5.py` before enabling `trust_remote_code`. Its custom loader defaults to BF16, so this experiment explicitly casts the model to FP16 and records actual parameter dtypes. The retrieval task adapter and separate `Query:` / `Document:` prompts are used. Jina's CC-BY-NC-4.0 licence requires a separate commercial-use review before deployment.

The 0.6B GPU control and cross-encoder were recorded in the original environment (`transformers==4.55.0`), while 4B and Jina use the stronger environment (`transformers==4.57.6`). Keep both environments to reproduce the recorded runtime profiles; `results/strong_models/runtime_manifest.json` records them. In the commands below, `.venv/bin/python` is the original environment created using `requirements-lock.txt`.

```sh
.venv/bin/python -m evaluation.strong_benchmark --models qwen06_mps --model-dir models
```

For the official quantized 8B model, install the recorded Ollama version and start a local-only server in a second terminal. Keep the model store on the same filesystem as the weights: the importer hard-links the verified weight file to avoid duplicating it.

```sh
OLLAMA_HOST=127.0.0.1:11439 OLLAMA_MODELS="$PWD/ollama-models" OLLAMA_NO_CLOUD=1 OLLAMA_MAX_LOADED_MODELS=1 ollama serve
```

Then run:

```sh
.venv/bin/python -m evaluation.gguf_benchmark --gguf models/Qwen3-Embedding-8B-GGUF/Qwen3-Embedding-8B-Q4_K_M.gguf --model-store ollama-models
.venv/bin/python -m evaluation.reranker_benchmark --model-path models/Qwen3-Reranker-0.6B --batch-size 10
python -m evaluation.cli integrated-report
```

Run GPU configurations serially. The embedding runs cache document vectors, and compute every query again during timing. The 8B run uses last-token pooling and records GPU residency; its online time includes local HTTP transport. The cross-encoder uses BF16 because its FP16 run produced invalid scores and was excluded. It scores all 20 query–article pairs and records total pair tokenisation and inference latency. Its batch size of ten is the number of document pairs for one user query, while user requests remain serial. It is a distinct retrieval strategy and does not use either judge's labels at inference.

Use a copy of the delivered package when remeasuring to retain the recorded evidence. Different hardware and runtime versions may change timing and floating-point ranks. The main comparison fixes the same 76 test queries for both judges. Full original Jev test results are separately reported for all 89 test queries; zero-gain queries are omitted from nDCG averages. Rejection cutoffs for added models are selected using only the original 36 Jev calibration queries and held fixed across judges.

## Sources

- [Qwen3 embedding 4B](https://huggingface.co/Qwen/Qwen3-Embedding-4B)
- [Official Qwen3 embedding 8B GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-8B-GGUF)
- [Jina v5 text small](https://huggingface.co/jinaai/jina-embeddings-v5-text-small)
- [Qwen3 reranker 0.6B](https://huggingface.co/Qwen/Qwen3-Reranker-0.6B)
