# Medical Ministral 8B

[![Model on Hugging Face](https://img.shields.io/badge/🤗%20Model-Hugging%20Face-yellow)](https://huggingface.co/naazimsnh02/medical-ministral-8b)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/downloads/)

<p align="center">
  <img src="./cover.jpg" width="850" alt="Medical Ministral 8B Cover">
</p>

A specialized medical AI assistant fine-tuned on Mistral's Ministral-3-8B-Reasoning for clinical question answering, diagnostic reasoning, and patient education.

## Overview

This model is a medical reasoning assistant trained in two phases to provide strong capabilities for clinical scenarios:

- **Phase 1:** Medical knowledge foundation (Q&A, clinical conversations)
- **Phase 2:** Clinical reasoning and diagnostic thinking

Particularly effective at differential diagnosis and clinical decision-making, with strong performance on medical benchmarks.

## Model Details

| Property | Value |
|----------|-------|
| **Base Model** | [unsloth/Ministral-3-8B-Reasoning-2512](https://huggingface.co/unsloth/Ministral-3-8B-Reasoning-2512) |
| **Fine-tuning Method** | LoRA (2-phase curriculum learning) |
| **Context Length** | 2048 tokens |
| **Training Hardware** | NVIDIA L40S GPU |
| **Framework** | Unsloth + Hugging Face Transformers |
| **License** | Apache 2.0 |

### Training Datasets

- [Malikeh1375/medical-question-answering-datasets](https://huggingface.co/datasets/Malikeh1375/medical-question-answering-datasets)
- [ruslanmv/ai-medical-chatbot](https://huggingface.co/datasets/ruslanmv/ai-medical-chatbot)
- [FreedomIntelligence/medical-o1-reasoning-SFT](https://huggingface.co/datasets/FreedomIntelligence/medical-o1-reasoning-SFT)

## Performance

Evaluated on the **MMLU-Pro** benchmark (Biology and Health domains) to assess medical and biomedical reasoning capabilities.

> **Note:** Evaluations include both full-precision and 4-bit quantized inference with partial dataset evaluation due to hardware constraints.

### Full Precision Inference

| Domain | Samples Evaluated | Accuracy |
|--------|-------------------|----------|
| Biology & Health | 270 | 68.9% |

### 4-Bit Quantized Inference

| Domain | Samples Evaluated | Accuracy |
|--------|-------------------|----------|
| Biology | 390 | 68.7% |
| Health | 390 | 56.1% |

## Getting Started

### Requirements

- Python 3.8+
- PyTorch with CUDA support (recommended)
- Hugging Face Transformers 5.0.0rc0 or later

### Installation

```bash
pip install transformers==5.0.0rc0
pip install mistral-common --upgrade
```

### Quick Start

```python
import torch
from transformers import Mistral3ForConditionalGeneration, MistralCommonBackend

model_id = "naazimsnh02/medical-ministral-8b"

tokenizer = MistralCommonBackend.from_pretrained(model_id)
model = Mistral3ForConditionalGeneration.from_pretrained(
    model_id,
    torch_dtype=torch.float16,
    device_map="auto",
)

def chat(prompt: str) -> str:
    messages = [{"role": "user", "content": prompt}]

    tokenized = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        return_dict=True
    )

    device = model.device
    for key, val in tokenized.items():
        if torch.is_tensor(val):
            tokenized[key] = val.to(device)

    input_length = tokenized["input_ids"].shape[1]

    output = model.generate(
        **tokenized,
        max_new_tokens=4096,
        temperature=0.7,
        do_sample=True,
        top_p=0.9,
    )[0]

    generated_tokens = output[input_length:]
    decoded = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    return decoded.strip()

# Example usage
result = chat(
    "Given the symptoms of sudden weakness in the left arm and leg, recent long-distance travel, "
    "and the presence of swollen and tender right lower leg, what specific cardiac abnormality is most likely "
    "to be found upon further evaluation that could explain these findings?"
)
print(result)
```

## Use Cases

### ✅ Recommended Applications

- **Patient Education**: Explaining medical conditions in accessible language
- **Clinical Decision Support**: Providing reasoning for differential diagnoses
- **Medical Content Generation**: Creating educational materials and clinical summaries
- **Healthcare Chatbots**: Powering conversational medical assistance systems
- **Medical Training**: Supporting medical students with detailed explanations

### ❌ Out-of-Scope / Limitations

- **Not a replacement for professional medical advice** - Always consult qualified healthcare professionals
- **Not for emergency medical situations** - Cannot be used for time-critical clinical decisions
- **Not validated for direct clinical decision-making** - Use only for educational and informational purposes
- **Not trained on patient-specific health records** - Cannot access or process individual patient data

> **⚠️ Disclaimer:** This model is designed for educational and informational purposes only. Always consult qualified healthcare professionals for medical decisions. The creators are not liable for any consequences resulting from the use of this model.

## Citation

If you use this model in your research or projects, please cite:

```bibtex
@misc{medical-ministral-8b,
  author = {naazimsnh02},
  title = {Medical Ministral 8B: A Clinical Reasoning Model},
  year = {2025},
  publisher = {Hugging Face},
  howpublished = {\url{https://huggingface.co/naazimsnh02/medical-ministral-8b}},
  note = {Model available at Hugging Face}
}
```

## Acknowledgments

- **Base Model**: [Mistral AI](https://www.mistral.ai/) - Ministral 3 8B Reasoning
- **Fine-tuning Framework**: [Unsloth](https://github.com/unslothai/unsloth) - Efficient LoRA training
- **ML Framework**: [Hugging Face Transformers](https://huggingface.co/docs/transformers/)
- **Training Resources**: NVIDIA L40S GPU

## License

This project is licensed under the **Apache License 2.0** - see the [LICENSE](LICENSE) file for details.

The model inherits the Apache 2.0 license from the base Ministral model. Please refer to the base model's license terms for usage guidelines.

## Author

**naazimsnh02** - [Hugging Face Profile](https://huggingface.co/naazimsnh02)

---

**Repository**: This GitHub repository contains the model documentation and inference code. For the full model weights and to download the model, visit the [Hugging Face Model Hub](https://huggingface.co/naazimsnh02/medical-ministral-8b).
