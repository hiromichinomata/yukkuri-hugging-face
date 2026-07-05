# Yukkuri Reimu and Yukkuri Marisa's Hugging Face Hands-on

> Table of contents for a format where Reimu says "this looks hard…" while still typing along, and Marisa explains with "that's exactly why you learn by doing, ZE!"

---

## Chapter 0: Introduction — How to Use This Book

- 0.1 Characters and roles (Reimu = fellow learner, Marisa = guide)
- 0.2 The big picture of Hugging Face in this book
- 0.3 Required environment (Python, GPU or not, Google Colab is fine too)
- 0.4 How to run the hands-ons (read → run → tweak → reflect)
- 0.5 Mini glossary (model, tokenizer, inference, fine-tuning…)

---

## Chapter 1: Let's Peek at the Hugging Face Hub

- 1.1 What is the Hub? Why does everyone use it?
- 1.2 Creating an account and issuing a token
- 1.3 How to read model cards and dataset cards
- 1.4 The habit of checking licenses and terms of use
- **Hands-on 1-A** Find a model you like on the Hub and read its README
- **Hands-on 1-B** Log in with `huggingface-cli login`
- **Hands-on 1-C** Download a model locally and peek inside

---

## Chapter 2: Experience "3-Line Inference" with Pipeline

- 2.1 Installing the Transformers library
- 2.2 What is `pipeline` — a mechanism that handles preprocessing through inference in one go
- 2.3 Try text classification and sentiment analysis
- 2.4 Try translation, summarization, and question answering
- 2.5 Touch on image classification and object detection (Vision)
- 2.6 Touch on speech recognition (Whisper and others)
- **Hands-on 2-A** Sentiment analysis on Japanese text
- **Hands-on 2-B** Swap-and-compare experiment with an English–Japanese translation pipeline
- **Hands-on 2-C** Swap models on the same task and compare accuracy and speed
- End of chapter Common errors and fixes (CUDA, out of memory, model name typo)
- End of chapter Review quiz (Reimu vs Marisa)

---

## Chapter 3: Tokenizer — Turning strings into a form models understand

- 3.1 Why tokenization is needed
- 3.2 Basics of `AutoTokenizer`
- 3.3 Encode, decode, and special tokens
- 3.4 Padding and truncation
- 3.5 Batch processing and `DataCollator`
- **Hands-on 3-A** Compare the same sentence across multiple model tokenizers
- **Hands-on 3-B** Split long text and run batch inference
- **Hands-on 3-C** Extend a tokenizer by adding custom vocabulary

---

## Chapter 4: Model — Peeking a little inside

- 4.1 Differences between classes like `AutoModel` / `AutoModelForCausalLM`
- 4.2 Configuration (`config.json`) and weights (`.safetensors` / `.bin`)
- 4.3 `device_map` and when to use GPU vs CPU
- 4.4 Inference mode (`model.eval()`) and why to stop gradient computation
- 4.5 Basic parameters for generation (`generate`)
- **Hands-on 4-A** Run forward manually without Pipeline
- **Hands-on 4-B** Tweak temperature, top_p, and max_new_tokens for text generation
- **Hands-on 4-C** Save memory with 8bit / 4bit quantization (optional)

---

## Chapter 5: Datasets — Preparing and preprocessing data

- 5.1 Role of the `datasets` library
- 5.2 Loading datasets from the Hub
- 5.3 `map` / `filter` / `train_test_split`
- 5.4 How to build a tokenized dataset
- 5.5 Tips for large data (streaming, caching)
- **Hands-on 5-A** Load a public dataset and inspect its contents
- **Hands-on 5-B** Turn a preprocessing pipeline into functions
- **Hands-on 5-C** Convert your own CSV into a Dataset

---

## Chapter 6: Fine-tuning with Trainer

- 6.1 What is fine-tuning for?
- 6.2 Key options in `TrainingArguments`
- 6.3 Basic flow of `Trainer` (train → evaluate → save)
- 6.4 Evaluation metrics (accuracy, F1, perplexity, etc.)
- 6.5 Checkpoint saving and pushing to the Hub
- 6.6 Overfitting, learning rate, and batch size tips
- **Hands-on 6-A** Fine-tune a text classification model on a small dataset
- **Hands-on 6-B** View learning curves with TensorBoard / W&B
- **Hands-on 6-C** Publish a trained model to the Hub

---

## Chapter 7: PEFT / LoRA — Fine-tuning with less GPU

- 7.1 Full parameter update vs partial update
- 7.2 The idea behind LoRA / QLoRA
- 7.3 Using the `peft` library
- 7.4 Inference with adapters loaded on a base model
- **Hands-on 7-A** Light fine-tuning of a causal language model with LoRA
- **Hands-on 7-B** Save and share adapters only
- **Hands-on 7-C** Switch between multiple LoRAs and compare

---

## Chapter 8: Making inference faster, cheaper, and production-ready

- 8.1 Batch inference and throughput
- 8.2 Overview of optimization options in `transformers`
- 8.3 A look at ONNX / Optimum
- 8.4 Server inference options like vLLM / TGI (overview)
- 8.5 Trade-offs between cost and latency
- **Hands-on 8-A** Measure the same model with different batch sizes
- **Hands-on 8-B** Run an inference Docker image (optional)

---

## Chapter 9: Building a demo app with Gradio

- 9.1 Why demos matter (reproducibility, sharing, feedback)
- 9.2 Basic Gradio UI components
- 9.3 Putting a model on a web UI
- 9.4 Deploying to Hugging Face Spaces
- 9.5 Handling Secrets and API keys
- **Hands-on 9-A** Build a text classification demo with Gradio
- **Hands-on 9-B** Push to Spaces and share the URL
- **Hands-on 9-C** Experience the difference between GPU Space and CPU Space

---

## Chapter 10: Capstone Project — Yukkuri live-commentary bot

- 10.1 Project planning (Reimu: "Can't we make our own show?")
- 10.2 Data collection strategy (scripts, subtitles, existing corpora)
- 10.3 Preprocessing and tokenizer tuning
- 10.4 Choosing a base model (Japanese LLM)
- 10.5 LoRA fine-tuning
- 10.6 Inference script and prompt design
- 10.7 Publishing with Gradio + Spaces
- 10.8 Improvement cycle (evaluate → add data → retrain)
- **Final Hands-on** Complete the project using techniques from Chapters 1–9

---

## Appendices

- [Appendix A: Environment setup cheat sheet](appendix-a.md) (venv, CUDA, Colab, Kaggle)
- [Appendix B: Frequently used CLI commands](appendix-b.md)
- [Appendix C: Model selection flowchart](appendix-c.md)
- [Appendix D: Troubleshooting guide](appendix-d.md)
- [Appendix E: Reference links](appendix-e.md) (official docs, courses, community)
- [Appendix F: Index of completed hands-on code by chapter](appendix-f.md)

---

## Author notes (for TOC; not for readers)

| Chapter | Typical Reimu line | Typical Marisa line |
|---------|-------------------|---------------------|
| Intro | "What's HF short for?" | "Hugging Face, ZE! Think of it like GitHub for AI" |
| Pipeline | "It really runs in 3 lines?" | "Starting with the magic `pipeline` is the shortcut, ZE" |
| FT | "You need a GPU, right…" | "You can start small even on Colab" |
| Capstone | "We're really going public with our show?" | "Put it on Spaces and you can stream to the whole world, ZE" |

At the end of each chapter, add **"Reimu's Notebook"** (3-line summary) and **"Marisa's One More Thing"** (1 advanced topic) — easy to reuse as-is for yukkuri explainer video structure.
