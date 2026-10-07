# PDF Summarizer – AI Assistant

An AI-powered tool that summarises long PDF documents with a fine-tuned **LED (Longformer Encoder-Decoder)** transformer and reads the summary aloud. It runs as a **Gradio** web app.

<img width="2398" height="1346" alt="PDF Summarizer web interface" src="https://github.com/user-attachments/assets/d6b53f7c-81c2-4c44-b005-d05eb2db031d" />

## Features

- Upload a PDF and get an AI-generated summary
- Convert the summary to speech and download the audio
- Fine-tune the model on your own PDF–summary pairs
- Web interface accessible from any device

## Results

Evaluation of the fine-tuned model (from `metrics.json`):

| Metric | Score | What it measures |
| :--- | :---: | :--- |
| ROUGE-1 | 0.291 | Word (unigram) overlap with the reference summary |
| ROUGE-L | 0.158 | Longest common subsequence with the reference |
| BLEU | 0.027 | N-gram precision against the reference |
| BERTScore F1 | 0.842 | Semantic similarity to the reference |

The high BERTScore alongside lower ROUGE/BLEU indicates that summaries capture the meaning of the reference while using different wording, which is expected for abstractive summarisation.

## Installation

Requires Python 3.10 or higher.

```bash
pip install -r requirements.txt
python Backend.py
```

Then open the URL shown in the terminal (default: `http://localhost:7861`).

## Project structure

```
PDF_Summarizer/
├── Backend.py          # Main application (Gradio UI + summariser)
├── train.py            # Fine-tuning script
├── requirements.txt    # Python dependencies
├── metrics.json        # Evaluation scores of the fine-tuned model
├── training_data/      # PDF files (*.pdf) and their summaries (*.txt)
├── checkpoints/        # Saved model checkpoints
├── outputs/            # Generated audio files
└── logs/               # Training logs (TensorBoard)
```

The `training_data/`, `checkpoints/`, `outputs/` and `logs/` folders are created automatically when the app or training script runs.

## Fine-tuning the model

1. Add your PDF files to the `training_data/` folder.
2. For each PDF, add a `.txt` file with the **same name** containing the ideal summary (e.g. `report.pdf` → `report.txt`).
3. Run the training script:
   ```bash
   python train.py
   ```
4. The fine-tuned model is saved to `checkpoints/final_model/`.
5. The app automatically uses the fine-tuned model when it is available.

Metrics (ROUGE-1, ROUGE-L, BLEU, BERTScore) are written to `metrics.json` after training.

## Configuration

| Setting | Value |
| :--- | :--- |
| Base model | `allenai/led-base-16384` |
| Max input tokens | 4096 |
| Training | 5 epochs, learning rate 5e-5 |
| Device | CUDA GPU if available, otherwise CPU |

## Requirements

- Python 3.10+
- 8 GB+ RAM (16 GB recommended for training)
- CUDA-capable GPU (optional, recommended for faster processing)

## Tech stack

`PyTorch` · `Hugging Face Transformers` · `Gradio` · `PyMuPDF` · `NLTK` · `gTTS` · `rouge-score` · `sacrebleu` · `bert-score`
