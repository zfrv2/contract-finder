# Contract Finder

**Find one clause in 510 real contracts, and show it only to people who may see it.** The project compares three ways to search and two ways to apply access rights.

![Design](docs/design.svg)

## At a glance
| | |
|---|---|
| **Problem** | Lawyers search long contracts by hand, and not everyone may read every contract |
| **Data** | [CUAD](https://github.com/TheAtticusProject/cuad): 510 real contracts with clauses marked by lawyers |
| **Size** | 39,997 passages, 26.8 million characters |
| **Test** | 1,040 questions about the 102 contracts of the public test part |
| **Tools** | Python, BM25, MiniLM (ONNX), Qwen3 through llama.cpp |

## Which search is best?
| Is the right passage among the first... | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| **Keywords (BM25)** | 42.0% | 61.3% | **70.5%** | 80.3% |
| Meaning (small embedding model) | 32.3% | 48.9% | 57.5% | 70.0% |
| Both together | 42.3% | 60.3% | 68.9% | 79.3% |

I expected both together to win. On this data it does not. Contracts use fixed words, and the questions use them too. A larger embedding model could change the result, and the test can answer that.

## Where should the access check be?
Search everything, then remove what a person may not see: **506 of 820 questions show an empty page**. Apply the rights inside the search: every question gets ten allowed results.

## The model copies, code checks
`answer.py` gives the five best passages to an open model (Qwen3, 4 billion parameters). The model copies one sentence. Code shows it only if the sentence stands in the contract word for word.

A first test with 24 questions on four contracts: **18 right**, 3 not shown, 3 wrong sentences shown. The program counts 19 right (`results_answers.json`). I read all answers, and one of them was about something else. The check blocked three answers: one was cut off, and two were good sentences with a page number in the middle of them in the file. 24 questions show how it works. They are not a score to rely on.

## Run it
```
pip install -r requirements.txt
git clone --depth 1 https://github.com/TheAtticusProject/cuad ../cuad      # unpack data.zip there
python search.py <folder with CUADv1.json and test.json> <model folder> ../cuad/category_descriptions.csv
python answer.py <same three> <model.gguf> 10
```
The model folder needs `mini/onnx/model.onnx` and `mini/onnx/tokenizer.json` from [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). The embedding step took 23 minutes on 4 cores.

## Read more
[Decisions](docs/decisions.md): what was chosen, what was given up, what would change it. [Way to production](docs/production.md): design step by step, size, six quality pillars.

## Limits
The questions are the standard descriptions from the data set. Real people ask in other words. The access rights are invented for the test. All contracts are in English.

## What this is
A demonstration by Zafer Yorgancı, built with the help of AI coding tools. It is not client work and has not run in production.

Data: CUAD v1, The Atticus Project, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The contracts are not part of this repository. `results_answers.json` holds short quotes from four of them.
