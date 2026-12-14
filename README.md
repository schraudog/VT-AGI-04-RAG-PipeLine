# Finding answers in NIST publications with RAG

**Mike Schrauder** · Course 04 · Python 3.12 · LangChain · FAISS · OpenAI

Can a question in everyday language lead you to the right passage in 239 pages of technical guidance? I built this retrieval-augmented generation (RAG) pipeline to find relevant passages across three NIST publications, generate an answer, and let the reader check the evidence.

[Read the project report](project_report.pdf) · [Explore the executed notebook](rag_pipeline.ipynb) · [Browse sample outputs](sample_outputs/)

## A question you can trace back to the page

> What are the four core functions of the NIST AI Risk Management Framework?

**GOVERN, MAP, MEASURE, and MANAGE.** The top result was [NIST AI 100-1](data/pdfs/NIST.AI.100-1.pdf), printed page 3 (PDF page 8), chunk `CHUNK_00017`. Its cosine similarity to the question was 0.771823.

The next two results were title and publication pages. Only the first passage answered the question. You can [compare the retrieved passages](sample_outputs/retrieval.txt) with [the generated answer](sample_outputs/answer.txt).

## What the evaluation showed

The original run used five questions about the documents and one unrelated question. I checked which publication ranked first, whether citations pointed to retrieved text, and whether that text supported each answer.

| Check | Original result |
| --- | --- |
| Expected publication ranked first | 5 of 5 in-scope questions |
| Citation IDs matched retrieved passages | 8 of 8 after correcting the parser |
| Answers fully supported by cited text | 3 of 5 |
| Answers partially supported by cited text | 2 of 5 |
| Unrelated question declined | 1 of 1 |

**Every citation pointed to a retrieved passage, yet two answers included claims the passages didn't establish.** For example, one answer explained that supervised learning uses labeled training data. The cited passage listed supervised learning techniques without explaining that requirement.

The [original evaluation log](sample_outputs/evaluation_original.txt) preserves an earlier counting error. The parser missed IDs grouped together in brackets. Notebook sections 11.4 and 11.5 show the correction. These results describe a small test set, so I would use a larger set before drawing conclusions about reliability.

## How the pipeline works

1. **Load and clean.** LangChain’s `PyPDFLoader` reads the [three source PDFs](data/pdfs/). The notebook removes recurring headers, repairs split words, and retains page references.
2. **Split the text.** `RecursiveCharacterTextSplitter` uses a 1,000-character limit and a 200-character overlap target. The resulting 834 chunks average 841.16 characters.
3. **Build the index.** OpenAI’s `text-embedding-3-small` converts each chunk into a 1,536-dimensional vector. FAISS `IndexFlatIP` ranks normalized vectors by cosine similarity.
4. **Retrieve and answer.** The pipeline retrieves the three closest passages and asks GPT-4.1 mini to answer from that evidence or decline when it is insufficient.
5. **Check the evidence.** Automated checks validate citation IDs. A separate human review checks the claims against the cited passages. Changed answers are flagged for a fresh review.

![Similarity scores across the evaluation questions](sample_outputs/similarity.png)

## Run locally

You can read the saved notebook outputs and report without an API key. Running the notebook sends document text and queries to the **direct OpenAI API** and incurs charges. The course instructions specify Azure OpenAI. This implementation uses the OpenAI client directly.

From a Linux terminal with Python 3.12 and Git installed, run the following commands. Skip the first two if you already have the repository open.

```bash
git clone https://github.com/schraudog/VT-AGI-04-RAG-PipeLine.git
cd VT-AGI-04-RAG-PipeLine
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp -n .env.example .env
```

Set `OPENAI_API_KEY` in your local `.env` file. Keep that file out of Git. Open the repository folder in VS Code, select the Python kernel from `.venv`, and run [rag_pipeline.ipynb](rag_pipeline.ipynb) in order.

The first run builds the index and caches results locally. Leave `FORCE_EVALUATION = False` to reuse eligible cached evaluations. Model checks and sample queries can still incur charges.

### Try your own question

After the notebook defines both functions, run this in a new cell.

```python
results = semantic_search("How does NIST define trustworthy AI?")
generate_rag_answer(results)
```

## Reproducing the results

The original run on Pop!_OS used Python 3.12.3, LangChain 1.6.0, FAISS 1.16.1, OpenAI 3.68.0, pypdf 7.3.1, pandas 3.1.2, and ipykernel 7.4.0. The [requirements file](requirements.txt) lists direct dependencies. Package versions can change text extraction, chunk IDs, and rankings.

| Original measurement | Result |
| --- | ---: |
| Embedding 167,752 tokens | 9.87 seconds · estimated $0.00336 |
| Reloading cached vectors | 0.0146 seconds |
| Evaluating six questions | 5,676 tokens · estimated $0.00293 |
| Mean response time | 3.46 seconds per question |

Costs exclude setup tests and infrastructure. Generated answers, token counts, and timing can vary across runs.

## What I would improve next

- Retrieve neighboring passages when a definition or explanation crosses a page boundary.
- Check each factual claim against the cited text before returning the answer.
- Add visual extraction for diagrams. The PDF loader captured the caption for Figure 1 in NIST AI 100-1 but missed the relationships shown in the figure.
