# Week 4 – Tokenizer Lab: Comparison of BPE, WordPiece, and SentencePiece Tokenizers

## 1. Aim
To implement and compare three subword tokenization approaches—**Byte Pair Encoding (BPE)**, **WordPiece**, and **SentencePiece**—using **English**, **Telugu**, and **Hindi** sample sentences, and observe how each tokenizer splits text into token pieces, assigns numeric token IDs, and differs in total token count.

---

## 2. Objectives
- Understand why tokenization is required before text is processed by a language model.
- Observe the difference between word-level and subword-level splitting.
- Run pretrained tokenizers representing BPE (`gpt2`), WordPiece (`bert-base-multilingual-cased`), and SentencePiece (`xlm-roberta-base`).
- Compare token pieces, token IDs, and token counts across English, Telugu, and Hindi.
- Explain why token counts differ across tokenizer vocabularies, scripts, and training data.

---

## 3. Theory
A **tokenizer** converts raw text into smaller units called **tokens** (complete words, subword pieces, punctuation marks, or byte/character-level units) and maps each token to a numeric **token ID** that neural language models can embed and process.

| Tokenizer | Basic Idea | Pretrained Model Used |
| :--- | :--- | :--- |
| **BPE (Byte Pair Encoding)** | Builds subword units by repeatedly merging frequent adjacent symbol pairs. GPT-2 uses **byte-level BPE**, representing whitespace with `Ġ` and splitting unknown UTF-8 sequences into individual bytes. | `gpt2` |
| **WordPiece** | Uses a learned subword vocabulary; words not in the vocabulary are split into subword pieces prefixed with `##` for continuation fragments, framed by `[CLS]` and `[SEP]`. | `bert-base-multilingual-cased` |
| **SentencePiece** | A language-independent tokenization framework that learns subword units directly from raw text without language-specific pre-tokenization (marking word starts with `▁`). XLM-R uses SentencePiece with a BPE model and `<s>`/`</s>` markers. | `xlm-roberta-base` |

> **Important Comparison Note:** This lab compares real pretrained tokenizers rather than three algorithms trained on the same corpus with identical vocabulary sizes. Because `gpt2` is primarily English-trained while `bert-base-multilingual-cased` and `xlm-roberta-base` are multilingual, token-count differences reflect both the tokenization mechanism and each model's vocabulary and training data. SentencePiece is a framework (supporting BPE or Unigram), not a single algorithm.

---

## 4. Requirements
- **OS:** Windows 10 / Windows 11
- **Python:** 3.10 or later (tested on Python 3.12.10)
- **IDE / Terminal:** Visual Studio Code / PowerShell (UTF-8 output enabled for Telugu & Hindi rendering)
- **Libraries (`requirements.txt`):**
  - `transformers`
  - `sentencepiece`
  - `pytest` (for automated test execution)
- **Network:** Internet access on the first run to download pretrained tokenizer files from Hugging Face Hub.

---

## 5. Installation
1. Activate your Python virtual environment (or use your configured Python 3.12 environment).
2. Navigate to `SKILL/WEEK4/` and install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

---

## 6. Procedure
1. Create the `SKILL/WEEK4/` directory with `requirements.txt`, `tokenizer_comparison.py`, `test_tokenizer_comparison.py`, `.gitignore`, and `outputs/`.
2. Define the three pretrained tokenizers (`gpt2`, `bert-base-multilingual-cased`, `xlm-roberta-base`) and multilingual sample texts in English, Telugu, and Hindi.
3. Load each tokenizer via `AutoTokenizer.from_pretrained(...)`.
4. Encode each sentence using `add_special_tokens=True` and `truncation=False`, convert `input_ids` back to token pieces via `convert_ids_to_tokens(...)`, and print token pieces, token IDs, and token counts.
5. Run automated unit tests (`unittest` / `pytest`) and execute `tokenizer_comparison.py` with UTF-8 console encoding to record actual outputs.

---

## 7. Implementation

### Project Structure
```text
WEEK4/
├── .gitignore
├── README.md
├── requirements.txt
├── tokenizer_comparison.py
├── test_tokenizer_comparison.py
└── outputs/
    └── test_and_run_output.txt
```

### Core Components (`tokenizer_comparison.py`)
- `configure_utf8_output()`: Reconfigures `sys.stdout` / `sys.stderr` to UTF-8 so Telugu (`ಕ`/`కృ...`) and Hindi (`कृ...`) characters display cleanly without encoding errors on Windows.
- `load_tokenizers()`: Downloads/loads `gpt2`, `bert-base-multilingual-cased`, and `xlm-roberta-base` via `transformers.AutoTokenizer`.
- `compare_tokenizers(loaded_tokenizers)`: Iterates over `English`, `Telugu`, and `Hindi` inputs, tokenizes each with all three tokenizers, and prints token pieces, token IDs, and total token counts.
- `test_tokenizer_comparison.py`: Automated unit tests verifying model configuration, Unicode script preservation, `AutoTokenizer.from_pretrained` loading, output formatting, and `main()` orchestration.

---

## 8. Actual Results

### Automated Tests
- `python -m unittest test_tokenizer_comparison.py -v`: **5 passed in 0.004s**
- `python -m pytest test_tokenizer_comparison.py -v`: **5 passed in 4.48s**

### Live Tokenizer Comparison Summary (`python tokenizer_comparison.py`)

| Language | Input Text | BPE (`gpt2`) | WordPiece (`bert-base-multilingual-cased`) | SentencePiece (`xlm-roberta-base`) |
| :--- | :--- | :---: | :---: | :---: |
| **English** | `Artificial intelligence is changing the world.` | **8** | **10** | **10** |
| **Telugu** | `కృత్రిమ మేధస్సు ప్రపంచాన్ని మారుస్తోంది.` | **112** | **18** | **14** |
| **Hindi** | `कृत्रिम बुद्धिमत्ता दुनिया को बदल रही है।` | **68** | **17** | **14** |

- **English Tokens:**
  - `BPE - GPT-2` (8): `['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġchanging', 'Ġthe', 'Ġworld', '.']`
  - `WordPiece - Multilingual BERT` (10): `['[CLS]', 'Arti', '##ficial', 'intelligence', 'is', 'changing', 'the', 'world', '.', '[SEP]']`
  - `SentencePiece - XLM-R` (10): `['<s>', '▁Artificial', '▁', 'intelligence', '▁is', '▁changing', '▁the', '▁world', '.', '</s>']`
- **Telugu Tokens:**
  - `BPE - GPT-2` (112): Splits each multi-byte UTF-8 Telugu character into individual byte-level tokens (e.g., `'à'`, `'°'`, `'ķ'`).
  - `WordPiece - Multilingual BERT` (18): `['[CLS]', 'క', '##ృ', '##త్రి', '##మ', 'మ', '##ే', '##ధ', '##స్', '##సు', 'ప్రపంచ', '##ాన్ని', 'మ', '##ారు', '##స్', '##తోంది', '.', '[SEP]']`
  - `SentencePiece - XLM-R` (14): `['<s>', '▁', 'కృత', '్రి', 'మ', '▁మే', 'ధ', 'స్సు', '▁ప్రపంచ', 'ాన్ని', '▁మారు', 'స్తోంది', '.', '</s>']`
- **Hindi Tokens:**
  - `BPE - GPT-2` (68): Splits Hindi Devanagari characters into byte-level fragments (e.g., `'à¤'`, `'ķ'`, `'à¥'`, `'ĥ'`).
  - `WordPiece - Multilingual BERT` (17): `['[CLS]', 'क', '##ृत', '##्र', '##िम', 'ब', '##ुद्ध', '##िम', '##त्ता', 'दुनिया', 'को', 'ब', '##दल', 'रही', 'है', '।', '[SEP]']`
  - `SentencePiece - XLM-R` (14): `['<s>', '▁कृत', '्रि', 'म', '▁बुद्धि', 'म', 'त्ता', '▁दुनिया', '▁को', '▁बदल', '▁रही', '▁है', '।', '</s>']`

Full verbatim terminal output and token IDs are archived in [`outputs/test_and_run_output.txt`](outputs/test_and_run_output.txt).

---

## 9. Observations
1. **Byte-level fallback inflates non-English token counts in `gpt2`:** On English, `gpt2` uses only `8` tokens, whereas on Telugu (`112` tokens) and Hindi (`68` tokens) it produces roughly **6–8x** more tokens because GPT-2's vocabulary lacks native Telugu/Devanagari subwords and falls back to UTF-8 bytes.
2. **Multilingual models handle Indic scripts efficiently:** Both `bert-base-multilingual-cased` (`18` Telugu / `17` Hindi) and `xlm-roberta-base` (`14` Telugu / `14` Hindi) preserve recognizable script subwords, with `xlm-roberta-base` producing the most compact tokenization for both Telugu and Hindi.
3. **Special tokens affect counts:** `bert-base-multilingual-cased` adds `[CLS]` and `[SEP]` (`+2` tokens), and `xlm-roberta-base` adds `<s>` and `</s>` (`+2` tokens), which explains why English is `10` tokens on both vs. `8` on `gpt2` even though `gpt2` splits `"Artificial"` (`Art` + `ificial`).
4. **Word-boundary conventions differ:** GPT-2 encodes spaces with `Ġ`, WordPiece marks continuations with `##`, and SentencePiece marks word beginnings with `▁`.

---

## 10. Conclusion
The Week 4 Tokenizer Lab successfully compared `gpt2` (BPE), `bert-base-multilingual-cased` (WordPiece), and `xlm-roberta-base` (SentencePiece) on English, Telugu, and Hindi inputs. The practical clearly demonstrates how tokenizer vocabulary coverage and subword encoding directly affect token counts, sequence length, and downstream LLM efficiency across languages.

---

## 11. Practice / Viva Questions & Answers

1. **What is tokenization, and why do language models need it?**
   Tokenization splits raw text into discrete units (tokens) and maps them to numeric IDs so neural networks—which operate on numbers rather than raw strings—can look up embeddings and process language.

2. **What is the difference between a word and a subword token?**
   A word token represents an entire space/punctuation-delimited word, whereas a subword token represents a smaller frequent piece of a word (such as `'Arti'` + `'##ficial'`), enabling models to handle rare, compound, or unseen words without an explosion in vocabulary size.

3. **Explain the basic idea of Byte Pair Encoding (BPE).**
   BPE starts with base characters (or bytes in GPT-2) and iteratively merges the most frequently occurring adjacent symbol pairs in a training corpus until the target vocabulary size is reached.

4. **How does WordPiece split an unknown or rare word?**
   WordPiece breaks an unknown word into the longest matching subword prefixes from its learned vocabulary, marking non-initial continuation pieces with `##` (or falling back to `[UNK]` if a character is absent).

5. **What is SentencePiece? Does SentencePiece always mean the Unigram algorithm?**
   SentencePiece is an unsupervised, language-independent text tokenizer and detokenizer framework that operates directly on raw Unicode text. It does **not** always mean Unigram—SentencePiece supports both **BPE** (used by XLM-R) and **Unigram** language model tokenization.

6. **Why might GPT-2 split Telugu or Hindi text into more tokens than a multilingual tokenizer?**
   GPT-2 was trained primarily on English text and uses byte-level BPE. Without Telugu or Devanagari subwords in its vocabulary, it decomposes each multi-byte UTF-8 character into multiple byte-level tokens (112 for Telugu, 68 for Hindi), whereas multilingual models include Telugu and Hindi subwords directly.

7. **Does a lower token count always mean that a tokenizer is better? Give a reason.**
   No. An overly aggressive vocabulary that merges very long phrases would yield lower token counts at the cost of a huge embedding table, higher memory usage, and poorer generalization on rare morphological forms; good tokenization balances sequence compactness with vocabulary size and cross-word generalization.

8. **What are token IDs, and where are they used?**
   Token IDs are unique integers assigned to each token in the tokenizer's vocabulary. They serve as row indices into the model's token embedding matrix and are also the targets predicted by the language model's output vocabulary head.

9. **Why should we compare tokenizers using the same input sentences?**
   Keeping the input text fixed eliminates content and length variation, ensuring that observed differences in token pieces and counts come strictly from the tokenizers' algorithms, vocabularies, and training corpora.

10. **What is the difference between token count and the number of characters in a sentence?**
    Character count measures individual Unicode characters (e.g., 46 characters in `"Artificial intelligence is changing the world."`), whereas token count measures how many vocabulary units the tokenizer produces (`8` for GPT-2, `10` for mBERT and XLM-R). For multi-byte scripts in byte-level BPE, token count can even exceed character count (e.g., `112` GPT-2 tokens for the `40`-character Telugu sentence).
