# Sweets Store Chatbot

<p>
  <img src="https://img.shields.io/badge/Python-Flask-3776AB?logo=python&logoColor=white" alt="Python and Flask" />
  <img src="https://img.shields.io/badge/PyTorch-intent_classifier-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch intent classifier" />
  <img src="https://img.shields.io/badge/Arabic_%2B_English-20_intents-0A7EA4" alt="Arabic and English, 20 intents" />
  <img src="https://img.shields.io/badge/Validation_accuracy-94.16%25-2E7D32" alt="Validation accuracy 94.16 percent" />
</p>

A bilingual **Arabic/English chatbot** for a sweets store, built with Flask, PyTorch, AraBERT, and SQL Server. It classifies customer intent, answers common store questions, solves simple arithmetic, and retrieves live product price, stock, and discount data through a parameterized stored-procedure call.

## Results

| Metric | Validation result |
|---|---:|
| Accuracy | **94.16%** |
| Macro F1 | **0.9397** |
| Weighted F1 | **0.9415** |
| Validation examples | **770** |
| Intent classes | **20** |

Full per-intent results are in [`classification_report.txt`](classification_report.txt).

<details>
<summary><strong>View the confusion matrix</strong></summary>

![Confusion matrix](confusion_matrix.png)

</details>

## Dataset and intent coverage

The repository includes parallel intent datasets:

| Dataset | Intents | Example patterns | Responses |
|---|---:|---:|---:|
| English | 20 | 655 | 398 |
| Arabic | 20 | 627 | 397 |
| **Total** | **20 shared classes** | **1,282** | **795** |

Covered intents include greeting, product information, product price, product availability, offers and discounts, order placement, order tracking, delivery, payment methods, returns, complaints, customer support, store location, help, and math.

Training applies augmentation before the 80/20 train/validation split:

- English: synonym augmentation and random word swaps.
- Arabic: random word swaps.
- Validation is evaluated with a classification report and confusion matrix.

## How it works

```mermaid
flowchart TD
    U[User message] --> L{Arabic or English?}
    L -->|Arabic| A[AraBERT embedding]
    L -->|English| B[spaCy lemmatization + bag of words]
    A --> N[PyTorch intent classifier]
    B --> N
    N --> I{Predicted intent}
    I -->|Price / stock / discount| S[Product matching]
    S --> D[(SQL Server: SearchProduct)]
    I -->|Math| M[SymPy arithmetic solver]
    I -->|General store question| R[Intent response templates]
    D --> O[Chat response]
    M --> O
    R --> O
```

### Intent classification

- A custom PyTorch feed-forward network with one hidden layer and dropout.
- English text is lemmatized with spaCy and encoded as a bag of words.
- Arabic text is represented with **AraBERT** (`aubmindlab/bert-base-arabertv2`) embeddings and Arabic tokenization/lemmatization support from Stanza.
- Training uses Adam, cross-entropy loss, early stopping on validation loss, and checkpoint saving to `best_model.pth`.

### Product answers from SQL Server

For `product_price`, `product_availability`, and `offers_and_discounts`, the app:

1. Loads product names from the `products` table.
2. Matches the user's wording against one or more products.
3. Calls the `SearchProduct` stored procedure with a bound parameter.
4. Calculates the discounted price and formats the answer in Arabic or English.

### Math support

The `math` intent recognizes Arabic and English operator words—such as “زائد”, “مضروب في”, “plus”, and “times”—then evaluates the extracted arithmetic expression with SymPy.

## Example questions

```text
What is the price of the cake?
Is chocolate cake available?
Are there any discounts on cookies?
What is 5 times 3?

سعر الكيكة كام؟
فيه خصم على الكوكيز؟
٥ مضروب في ٣ كام؟
```

## Repository structure

```text
Sweets-Store-Chatbot/
├── chat.py                         # Flask app and chat routing
├── main_functions.py               # NLP, AraBERT, model, and math utilities
├── train.py                        # Augmentation, training, and evaluation
├── file_training/
│   ├── english.json                # English intents
│   └── arabic.json                 # Arabic intents
├── templates/index.html            # Chat interface
├── classification_report.txt       # Per-intent validation metrics
├── confusion_matrix.png            # Validation confusion matrix
└── requirements.txt
```

## Run locally

### Prerequisites

- Python environment compatible with the pinned packages in `requirements.txt`
- Microsoft SQL Server with a `Sweets_Store` database
- A `products` table and a `SearchProduct` stored procedure returning the product fields expected by `chat.py`
- Internet access on first run to download AraBERT, Flan-T5, NLTK, spaCy, and Stanza assets
- CUDA GPU optional; CPU execution is supported by the code paths, but model downloads and inference will be slower

### 1. Install dependencies

```bash
git clone https://github.com/Mahmoud-Elqalini/Sweets-Store-Chatbot.git
cd Sweets-Store-Chatbot
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

### 2. Configure SQL Server

Copy [`.env.example`](.env.example) to `.env` and set your local server values:

```env
SQLSERVER_DRIVER=SQL Server
SQLSERVER_SERVER=localhost
SQLSERVER_DATABASE=Sweets_Store
SQLSERVER_TRUSTED_CONNECTION=yes
```

The database schema and `SearchProduct` stored procedure are external prerequisites; they are not included in this repository.

### 3. Train the intent model

```bash
python train.py
```

Training creates `best_model.pth`, refreshes `classification_report.txt`, and regenerates `confusion_matrix.png`.

### 4. Start the chatbot

```bash
python chat.py
```

Then open `http://127.0.0.1:5000`.

## API

| Route | Purpose |
|---|---|
| `GET /` | Render the chat interface |
| `POST /chat` | Accept `{"message": "..."}` and return `{"response": "..."}` |

## Implementation notes and limitations

- The trained `best_model.pth` artifact is not committed, so `train.py` must be run before `chat.py`.
- Product answers depend on the external SQL Server schema and `SearchProduct` procedure.
- General intents such as order tracking, cancellation, delivery, and returns currently return curated response templates; they do not query live order records.
- `chat.py` contains an experimental Flan-T5 natural-language-to-SQL helper and a keyword-based SQL validator, but the active chat flow does not execute generated SQL. Live product lookup uses the parameterized stored-procedure path instead.
- The math solver is intended for simple arithmetic expressions.
- The pinned dependency versions are from the original project environment and may need adjustment on newer Python versions.

## Author

**Mahmoud Elqalini**  
[GitHub](https://github.com/Mahmoud-Elqalini) · [LinkedIn](https://www.linkedin.com/in/mahmoudelqalini/)
