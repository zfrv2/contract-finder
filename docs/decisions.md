# Decisions

## 1. Keyword search first
**Question:** which search finds the clause?
**Options:** keywords (BM25), meaning (a small embedding model), or both.
**Chosen:** keywords. The right passage is in the top five for 70.5% of questions, against 57.5% and 68.9%.
**Given up:** questions in everyday language or in another language.
**Change it if:** a larger model wins on the same 1,040 questions.

## 2. Filter rights inside the search
**Options:** search everything and remove what is not allowed, or search only what is allowed.
**Chosen:** inside. If the filter comes afterwards, 506 of 820 questions show nothing.
**Given up:** the rights must be copied to the index and kept up to date.
**Change it if:** rights change every minute. Then check again before showing.

## 3. The model copies, it does not explain
**Why:** a copied sentence can be checked by code, a summary cannot.
**Given up:** friendly answers.
**Open:** a real sentence can still answer another question. So the user sees where it stands.

## 4. Passages of 1,000 characters that end at a paragraph or sentence
With an overlap of 200 characters, so that a clause at a border is not lost. Each passage keeps its position in the contract.
**Change it if:** the contracts have a clean structure with numbered clauses. Then cut by clause.

## 5. No vector database
40,000 vectors are 61 MB. They fit in memory.
**Change it if:** there are millions of passages. Then use PostgreSQL with pgvector, because the rights are in tables already.
