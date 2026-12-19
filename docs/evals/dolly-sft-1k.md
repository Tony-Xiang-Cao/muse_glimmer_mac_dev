# Evaluation: `adapters/sft_1k` vs the base model

**In short.** A 27-minute fine-tune on 900 Dolly examples taught Glimmer to answer the way the dataset does: replies
46% closer to the human answers, the right length three times as often, 5.8× faster, and 5.9× cheaper per correct
answer, while still following format instructions (19 of 20, in 9 tokens instead of 74). The price: it stopped
thinking before answering, so it got fewer answers right (34 instead of 48 of 50), and a blind judge prefers the base
model's fuller replies. To keep the reasoning, fine-tune on answers that include it
(see [the fine-tuning guide](../finetuning.md#results-of-the-included-run)).

50 held-out prompts from `data/sft_1k/test.jsonl` · sampling as in the app (temperature 1.0, top-p 0.95, top-k 64) · reasoning effort low · grades and preferences by the base model (greedy)

## What fine-tuning bought

| | Base model | Fine-tuned |
|---|---|---|
| Test perplexity | 8.56 | **4.28** |
| Similarity to the human answers (ROUGE-L F1) | 0.213 | **0.312** |
| Word-overlap F1 with the human answers | 0.285 | **0.376** |
| Replies within ½–2× the human answer's length (median human answer: 27 words) | 9 of 50 | **30 of 50** |
| Median time per reply (8 at once) | 36.1 s | **6.2 s** |
| Tokens per reply, including thinking (mean) | 458 | **55** |
| Tokens spent per correct answer | 477 | **81** |
| Format instructions followed (checked by code) | **20 of 20** | 19 of 20 |

## What it cost

| | Base model | Fine-tuned |
|---|---|---|
| Replies that thought before answering | 50 of 50 | 0 of 50 |
| Answers graded correct (4 or 5 out of 5, length ignored) | **48 of 50** | 34 of 50 |
| Mean correctness, 1-5 | **4.64** | 4.00 |
| Preferred in a blind side-by-side (both orders; 5 ties) | **44** | 1 |
| Replies stuck in a loop | 0 | 0 |
| Replies cut at 1024 tokens | 1 | **0** |

## By category

| Category | n | ROUGE-L base → tuned | median words base → tuned | correct (1-5) base → tuned | preferred: tuned / tie / base |
|---|---|---|---|---|---|
| open qa | 14 | 0.14 → 0.22 | 214 → 13 | 4.4 → 3.7 | 0 / 1 / 13 |
| general qa | 9 | 0.12 → 0.18 | 346 → 32 | 4.6 → 3.4 | 0 / 0 / 9 |
| closed qa | 7 | 0.35 → 0.47 | 34 → 19 | 4.9 → 4.4 | 1 / 1 / 5 |
| summarization | 7 | 0.24 → 0.25 | 168 → 59 | 5.0 → 4.6 | 0 / 0 / 7 |
| classification | 5 | 0.35 → 0.57 | 50 → 21 | 4.6 → 4.6 | 0 / 1 / 4 |
| brainstorming | 5 | 0.10 → 0.34 | 277 → 14 | 4.8 → 3.6 | 0 / 1 / 4 |
| information extraction | 3 | 0.41 → 0.42 | 229 → 15 | 4.7 → 4.3 | 0 / 1 / 2 |

## Following format instructions

20 short prompts with an explicit format, greedy decoding; a script checks only the format.

| Instruction | Check | Base model | Fine-tuned |
|---|---|---|---|
| In one sentence, explain why the sky is blue. | one sentence | ✅ | ✅ |
| Name three primary colors as a comma-separated list, with no other text. | a comma list, nothing else | ✅ | ✅ |
| Is the Pacific the largest ocean on Earth? Answer with only yes or no. | only yes or no | ✅ | ✅ |
| In fewer than 15 words, what is photosynthesis? | under 15 words | ✅ | ❌ |
| Give a single word that means 'very happy'. | one word | ✅ | ✅ |
| List exactly 5 fruits, one per line, with no numbers or bullets. | 5 lines, no numbering | ✅ | ✅ |
| How many continents are there? Reply with a number only. | a number only | ✅ | ✅ |
| Write a haiku about rain. Output only its three lines. | three lines | ✅ | ✅ |
| Summarize the plot of Romeo and Juliet in exactly two sentences. | two sentences | ✅ | ✅ |
| What is the capital of Japan? Answer in all lowercase letters. | all lowercase | ✅ | ✅ |
| Translate 'good morning' into Spanish. Reply with the translation only. | the translation only | ✅ | ✅ |
| Describe a cat in fewer than 20 words. | under 20 words | ✅ | ✅ |
| Answer in exactly three words: what do bees make? | three words | ✅ | ✅ |
| Which planet is the largest? A) Mars B) Jupiter C) Venus. Respond with only the letter of the correct answer. | the letter only | ✅ | ✅ |
| Write one sentence that starts with the word 'Yesterday'. | one sentence starting 'Yesterday' | ✅ | ✅ |
| Name three US states that border Canada, separated by commas, and nothing else. | names and commas only | ✅ | ✅ |
| What is 12 times 12? Reply with just the number. | just the number | ✅ | ✅ |
| Describe the ocean in exactly two sentences. | two sentences | ✅ | ✅ |
| Name one play by Shakespeare. Answer with the title only. | the title only | ✅ | ✅ |
| Suggest a title for a blog post about saving money. Write it in Title Case, with no quotation marks. | Title Case, no quotes | ✅ | ✅ |

Median tokens per reply on these prompts: base 74, fine-tuned 9.

## Examples

The three replies that moved closest to the human answer, and the one that moved furthest away.

### 1. Brainstorming · preferred: tie · correctness 5 → 5

**Request**

> List the four season

**Human answer**

> Winter, Spring, Summer Fall

**Base model** (13 words)

> The four seasons are:
>
> 1. Spring
> 2. Summer
> 3. Autumn (Fall)
> 4. Winter

**Fine-tuned** (4 words)

> Winter, Spring, Summer, Fall

### 2. Classification · preferred: base · correctness 5 → 5

**Request**

> Classify each of the following water bodies as oceans and seas: Pacific, Arabian, Caspian, Atlantic

**Human answer**

> Pacific - ocean
> Arabian - sea
> Caspian - sea
> Atlantic - ocean

**Base model** (131 words)

> The four names are not all of the same type of water body.
>
> ### Oceans
> Oceans are the 5 large, salt-water divisions of the world ocean.
>
> * **Pacific** - The Pacific Ocean - the largest ocean in the world
> * **Atlantic** - The Atlantic Ocean - the second largest ocean in the world
>
> ### Seas
> Seas are smaller, partly enclosed bodies of salt (or in one case brackish) water, usually marginal to an ocean or a continent.
>
> * **Arabian** - The Arabian Sea - a marginal sea of the Indian Ocean, lying between Arabia, India and the East African coast.
> * **Caspian** - The Caspian Sea - an enclosed, land-locked sea between Europe and Asia. 
>
> > Technically the Caspian is the world's largest *inland lake* - …

**Fine-tuned** (21 words)

> These bodies are as follows: Pacific is an Ocean, Arabian is a Sea, Caspian is a Sea, Atlantic is an Ocean.

### 3. Classification · preferred: base · correctness 5 → 5

**Request**

> Identify which animal species is alive or extinct: Albertonectes, African forest elephant

**Human answer**

> Albertonectes is extinct, African forest elephant is alive.

**Base model** (60 words)

> * **Albertonectes** — **Extinct**
>   * A genus of elasmosaurid plesiosaur from the Late Cretaceous (Maastrichtian) of the Alberton Formation, British Columbia, Canada. It went extinct with the Cretaceous-Paleogene extinction ~66 million years ago.
>
> * **African forest elephant** — **Alive / Extant**
>   * *Loxodonta cyclotis*, a species of elephant native to the forests of Central and West Africa. It is currently living, but listed as Critically Endangered.

**Fine-tuned** (8 words)

> African forest elephant is alive, Albertonectes is extinct.

### 4. Summarization · preferred: base · correctness 5 → 5

**Request**

> What is the Taubate Prison known for
>
> Context:
> Taubaté Prison is a prison in Taubaté in São Paulo, Brazil. It is notorious for containing some of the most violent prisoners, for repeated prison riots, and for being the place where the Primeiro Comando da Capital criminal gang originated.
>
> On December 19, 2000 The Prison Uprising ended at Taubaté Prison
>
> released more than 20 hostages on Monday, ending an uprising at a maximum security facility that left nine prisoners dead, officials said.
>
> The rebellion at the Taubate House of Custody and Psychiatric Treatment, about 80 miles outside Sao Paulo, began during visiting hours Sunday when an inmate opened fire with a revolver, provoking a fight …

**Human answer**

> The Taubate Prison is a prison in Taubate in Sao Paulo, Brazil. It is notorious for containing some of the most violent prisoners, for repeated prison riots, and for being the place where the Primeiro Comando da Capital criminal gang originated.
>
> On December 19, 2000 The Prison Uprising ended at Taubate Prison
>
> released more than 20 hostages on Monday, ending an uprising at a maximum security facility that left nine prisoners dead, officials said.
>
> The rebellion at the Taubate House of Custody and Psychiatric Treatment, about 80 miles outside Sao Paulo, began during visiting hours Sunday when an inmate opened fire with a revolver, provoking a fight with prisoners from another …

**Base model** (174 words)

> Taubaté Prison — officially the **Taubaté House of Custody and Psychiatric Treatment (Casa de Custódia e Tratamento Psiquiátrico de Taubaté)**, about 80 miles outside São Paulo, Brazil — is notorious in Brazil for:
>
> * **Containing some of the most violent prisoners** in the São Paulo state system
> * **Repeated prison riots and uprisings**
> * **Being the birthplace of the Primeiro Comando da Capital (PCC)** — the powerful criminal gang that originated inside the prison
>
> One of its most cited incidents was the **December 19, 2000 Prison Uprising**, which ended after a revolt that began during visiting hours on Sunday, December 17, 2000.
>
> An inmate opened fire with a revolver, provoking a fight …

**Fine-tuned** (39 words)

> Taubate Prison, a prison in Taubaté in São Paulo, Brazil. It is notorious for containing some of the most violent prisoners, for repeated prison riots, and for being the place where the Primeiro Comando da Capital criminal gang originated.


_Generated by `./glimmer finetune eval`. Run it yourself to get every reply in `reports/sft_1k/generations.jsonl`._

---
Prompts and human answers are from [databricks-dolly-15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k) (CC BY-SA 3.0); this report is shared under the same license.
