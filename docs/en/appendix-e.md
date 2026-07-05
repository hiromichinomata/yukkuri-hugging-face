# Appendix E: Reference Links

> Official docs, courses, and community. URLs are as of writing time. If 404, search within the site.

---

**Reimu**  
After finishing the book, where should I look?

**Marisa**  
**Official docs** are the right route, ZE. Community is for questions. Bookmark these links and reuse them.

---

## E.1 Hugging Face Official

| Name | URL | Purpose |
|------|-----|---------|
| Hub home | https://huggingface.co | Search models & datasets |
| Transformers docs | https://huggingface.co/docs/transformers | API reference |
| Datasets docs | https://huggingface.co/docs/datasets | Data loading & `map` |
| Hub client | https://huggingface.co/docs/huggingface_hub | CLI, auth, upload |
| PEFT | https://huggingface.co/docs/peft | LoRA, etc. |
| Accelerate | https://huggingface.co/docs/accelerate | Distributed & mixed precision |
| Gradio | https://www.gradio.app/docs | UI |
| Spaces docs | https://huggingface.co/docs/hub/spaces | Deploy |
| Model Cards | https://huggingface.co/docs/hub/model-cards | How to write README |
| License list | https://huggingface.co/docs/hub/repositories-licenses | Terms of use |

---

## E.2 Courses & Tutorials

| Name | URL | Notes |
|------|-----|-------|
| HF free courses | https://huggingface.co/learn | NLP / LLM courses |
| Transformers quick tour | https://huggingface.co/docs/transformers/quicktour | Official pipeline intro |
| Open Source AI Cookbook | https://huggingface.co/learn/cookbook | Recipe collection |
| PEFT quick tour | https://huggingface.co/docs/peft/quicktour | LoRA intro |

---

## E.3 PyTorch & Related

| Name | URL | Notes |
|------|-----|-------|
| PyTorch official | https://pytorch.org | |
| Get Started (CUDA) | https://pytorch.org/get-started/locally/ | Wheel selection |
| bitsandbytes | https://github.com/TimDettmers/bitsandbytes | 8bit / 4bit |

---

## E.4 Inference & Operations (Advanced)

| Name | URL | Notes |
|------|-----|-------|
| Optimum | https://huggingface.co/docs/optimum | ONNX, etc. (Chapter 8) |
| Text Generation Inference | https://github.com/huggingface/text-generation-inference | TGI |
| vLLM | https://github.com/vllm-project/vllm | Fast inference |
| Safetensors | https://huggingface.co/docs/safetensors | Weight format |

---

## E.5 Community

| Name | URL | Notes |
|------|-----|-------|
| HF forum | https://discuss.huggingface.co | Questions & bug reports |
| Discord | https://hf.co/join/discord | Chat |
| GitHub transformers | https://github.com/huggingface/transformers | Issues & PRs |
| GitHub datasets | https://github.com/huggingface/datasets | |

Tips when asking questions:

```
- transformers / datasets version
- Minimal repro code (~10 lines)
- Full error message
- GPU yes/no (output of check_env.py)
```

---

## E.6 Japanese Resources (Optional)

| Name | Notes |
|------|-------|
| Company tech blogs | Japanese model case studies (rinna, etc.) |
| Qiita / Zenn | Search for "Hugging Face", "LoRA" |
| This book's repo | `docs/en/` main text + appendices |

Japanese model example (Chapter 10):

- https://huggingface.co/rinna/japanese-gpt2-medium

---

## E.7 Where to Go Back in This Book

| Goal | Chapter |
|------|---------|
| Environment | Chapter 0, `appendix-a.md` |
| Hub | Chapter 1 |
| Quick start | Chapter 2 |
| Training | Chapters 6–7 |
| Publishing | Chapters 9–10 |
| Commands | `appendix-b.md` |
| Errors | `appendix-d.md` |
| Script index | `appendix-f.md` |

---

## Reimu's Notebook (Appendix E)

1. **Official docs** come first.  
2. If stuck, ask on the **forum** with a minimal repro.  
3. This book is a **beginner's single path** — go deeper via each official source.
