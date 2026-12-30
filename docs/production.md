# From experiment to production: contract search

The search and the rights scale well. The quality for each type of clause must be measured on the client's contracts.

## The design, step by step

1. A new contract arrives with its team and its confidentiality level.
2. Scanned pages are read (OCR). A person checks samples.
3. The text is cut at paragraph ends, and each piece keeps its position.
4. Keyword index and vectors are stored in one database with the rights.
5. A question carries the rights of the signed-in person into the query.
6. The model copies one sentence from the five best passages.
7. Code finds the sentence in the contract and shows its place.

## Size, calculated

| Fact | Value |
| --- | --- |
| Contracts | 100,000 |
| Passages, 78 for each contract | 7.8 million |
| Vectors, 384 numbers each | 12 GB |
| Creating vectors on one 4-core machine | about 74 hours |
| The same on ten machines | about 7.5 hours |

## Next three steps

1. Take 50 contracts and 200 questions from the legal team
2. Fix the weak clauses first, such as the agreement date
3. Pilot with five lawyers and measure their time

## Review with the six pillars of the AWS Well-Architected Framework

| Pillar | Shown in this work | Needed for production |
| --- | --- | --- |
| **Operations** | Test with 1,040 questions | New test set from the client's lawyers |
| **Security** | Filter inside the search | Test each night with a forbidden user |
| **Reliability** | Index can be rebuilt from files | Second copy of the database |
| **Performance** | Five passages, short prompts | Answer in under 5 seconds with a hosted model |
| **Cost** | No model is needed for the search | Count the lawyer's minutes saved |
| **Sustainability** | Small models on normal processors | Create vectors once, only for changed text |
