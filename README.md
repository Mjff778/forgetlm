# ForgetLM

A small language-model service that can delete a user's training data, retrain only the part of the model that saw it, and test that the result is bit-for-bit identical to a model that never saw that user.

> **Status: in progress, started December 2026.** This README describes the design and the plan. Nothing below is a finished result unless its box is checked in the [roadmap](#roadmap). Measured results will be added as I produce them.

## Use of AI

This project and its code are my own work. I write all the code in `forgetlm/` myself. I use AI tools to explain concepts and error messages, quiz me, and review code I have already written. This README was drafted with AI assistance from my project plan.

## The problem

Removing someone's rows from a database is easy. Removing their influence from a trained model is not, because it is spread across all the weights and cannot be picked out and subtracted. The reliable fix is to retrain from scratch without that person, which is too expensive to do for every request.

ForgetLM organizes training in advance so that each person's data can only affect a small, known part of the system. A deletion then retrains just that part.

The training data is Tiny Shakespeare, with each of its 299 speaking characters treated as one user. "Delete my data" becomes, for example, `DELETE /users/ROMEO`.

## What I am building

- **The model, from scratch in NumPy:** a tensor autograd engine, the Adam optimizer, an MLP, and a one-layer character-level Transformer with 59,840 parameters. PyTorch is used only in tests, as an independent check on my gradients.
- **Exact deletion:** sharded and sliced training with checkpoints, following the SISA method, and fully deterministic so that results can be compared by hash.
- **A service around it:** a REST API, a SQLite-backed job queue, and a background worker that recovers from being killed partway through a deletion.
- **An experiment:** does the act of deleting someone reveal who was deleted, and does the number of shards change that?

## How it works

### Training

1. Users are assigned to one of 4 shards and one of 4 slices by a SHA-256 hash of their name. A user's position depends only on their own name, so removing one person never moves anyone else.
2. Each shard trains its own independent model. It trains on slice 0, saves a checkpoint, continues on slices 0–1, saves again, and so on through slice 3.
3. To generate text, the 4 models each predict the next character and their probabilities are averaged.

### Deletion

Romeo hashes to shard 3, slice 2 (counting from 0). The checkpoint saved just before slice 2 was introduced has never seen him, so training can resume from there:

```text
           slice 0    slice 1    slice 2    slice 3
shard 0    keep       keep       keep       keep
shard 1    keep       keep       keep       keep
shard 2    keep       keep       keep       keep
shard 3    keep       keep       RETRAIN    RETRAIN
                               ^
                               resume from this checkpoint, without Romeo
```

That is 2 of 16 training stages. If a deleted user is equally likely to be in any slice, the expected cost with S shards and R slices is

$$\frac{1}{S}\cdot\frac{R+1}{2R}$$

of a full training run, or about 16% for 4 shards of 4 slices.

### Checking that the data is gone

I train a second copy of the affected shard that never included the user, using the same shard layout, seeds and training steps, then compare the SHA-256 of both sets of weights. Matching hashes mean that every bit of every weight is the same.

This only works if training is fully deterministic, which I expect to be the hardest engineering constraint in the project:

- one numerical thread, since changing the order of floating-point additions changes the result
- a separate random seed for every shard and slice, so training can restart from the middle
- a fixed order for concatenating users' text
- checkpoints that include Adam's moments and step count as well as the weights

## Service design

| Endpoint | Behavior |
| --- | --- |
| `POST /generate` | Generates text from the shards that are currently available. Returns 503 if none are. |
| `DELETE /users/{name}` | Records the request and returns 202 with a job ID. Repeating it returns the same job. |
| `GET /jobs/{id}` | Reports whether a deletion is queued, running, done or failed. |
| `GET /models` | Lists each shard's weight hash and whether it is available. |

Main design decisions:

- **Retraining runs in the background.** Marking the user as deleted and creating the job happen in one database transaction, so a crash cannot leave one without the other.
- **A shard goes offline as soon as a deletion is requested.** It returns only when *every* pending deletion in that shard has finished. If two users in one shard are waiting, completing the first job can still leave the second user's data in the model.
- **Interrupted jobs are safe to repeat.** Retraining starts from an earlier checkpoint that it never modifies, and checkpoints are replaced atomically, so redoing a job should give the same weights as an uninterrupted run.

## The research question: does deletion leak who was deleted?

Suppose an attacker saved the model's outputs before a deletion, can query it again afterward, and has a list of candidate users with their text. The user whose text became least predictable is a natural guess:

$$\text{score}(u) = \text{mean}\left[\log p_{\text{before}} - \log p_{\text{after}}\right]$$

**Planned setup**

| Variable | Values |
| --- | --- |
| Shards | 1, 4 and 8, with 4 slices each |
| Deleted users | the same 30 randomly chosen users for every shard count |
| Amount deleted | all of a user's text, or a single passage |
| Candidates | 132 training users with at least 1,000 characters of text |
| Random seeds | 2, reported separately |

I will report how often the attacker's top guess is correct, with 95% Wilson confidence intervals, and compare shard counts using McNemar's test because the same users appear in each condition. I will also report validation loss and retraining cost for each shard count, since more shards make deletion cheaper but leave each model with less data. I will report the outcome even if sharding makes no measurable difference.

## Roadmap

Target for a complete first version: early January 2027.

- [ ] **Data and baselines:** data loading, a count-based bigram model, and the same bigram model trained by gradient descent
- [ ] **Autograd engine:** all tensor operations pass numerical gradient checks
- [ ] **MLP, Adam and checkpoints:** gradients match PyTorch, and resumed training matches uninterrupted training by hash
- [ ] **Transformer:** multi-head causal attention checked against a simple loop implementation
- [ ] **Sharded training:** two separate processes produce identical weights, and the 4 models work as an ensemble
- [ ] **Exact deletion:** hashes match a never-trained model for users in every slice, and the order of deletions does not matter
- [ ] **Service:** API, job queue and command line, including a test that kills the worker mid-deletion
- [ ] **Leakage experiment:** figure, results tables and analysis
- [ ] **Release:** Docker image, design document and demo video

### What the finished demo will show

1. **A secret disappears.** A fake user repeats `The vault code is qzxvkj.` The model should be able to recite the code before that user is deleted, and not after.
2. **The hashes match.** The model after deletion is identical to one that never saw the user.
3. **A crash does no damage.** The worker is killed during a deletion, restarts, finishes the job, and produces the same weights as an uninterrupted run.

### Planned layout

```text
forgetlm/
  data.py         load the plays, group text by speaker, encode characters
  tensor.py       autograd engine
  nn.py           MLP and Transformer
  optim.py        Adam
  train.py        training loop, evaluation, text generation
  checkpoint.py   save, load and hash model state
  sisa.py         sharding, slicing, training, deletion
  store.py        SQLite tables for users and jobs
  worker.py       background deletion worker
  api.py          FastAPI service
  cli.py          command line
tests/            tests for each module
experiments/      leakage and shard-count experiments
```

## Related work

The main components have been done before, and I do not claim them as new. This project is my own implementation of them, plus the experiment above.

| Work | What it did | How this project differs |
| --- | --- | --- |
| [Bourtoule et al., *Machine Unlearning*](https://arxiv.org/abs/1912.03817) ([code](https://github.com/cleverhans-lab/machine-unlearning)) | Introduced SISA, the sharding and slicing method used here | Applies it to a generative language model |
| [Kumar et al., *Privacy Adhering Machine Un-learning in NLP*](https://arxiv.org/abs/2212.09573) | Adapted SISA to BERT for text classification | Trains from scratch and generates text |
| [*Unlearning at Scale*](https://arxiv.org/abs/2508.12220) | Bit-exact deletion on models of up to 2.8 billion parameters by replaying recorded training | Uses sharding to limit how much is retrained, at a far smaller scale |
| [Machine Unlearning course](https://github.com/Shreyan1/machine-unlearning-course) | NumPy teaching notebooks, including bit-exact SISA | Adds a hand-written Transformer and a crash-safe service |
| [ForgetMeNet](https://github.com/OnePunchMonk/ForgetMeNet) | SISA behind a FastAPI service, with scikit-learn models | Uses a language model and tests exactness by hash |
| [Chen et al., *When Machine Unlearning Jeopardizes Privacy*](https://arxiv.org/abs/2005.02205) | Showed that comparing a model before and after deletion leaks membership. The attack was weaker against SISA, tested with 5 shards | Varies the number of shards, on a language model |
| [Wu et al., *Unlearned but Not Forgotten*](https://arxiv.org/abs/2505.24379) | Used the models before and after exact unlearning to extract deleted text from LLMs | Identifies who was deleted, and compares shard counts |
| [*Auditable Machine Unlearning for Privacy-Compliant Ransomware Detection*](https://arxiv.org/abs/2607.06860) | Measured membership inference with 5, 10 and 20 SISA shards on a ransomware detector | Studies a language model, with an attacker who compares it before and after deletion |

I have not found a study that varies the shard count of a language model and measures this kind of leakage. My search was not exhaustive, and I will repeat it before publishing results.

## Known limits

- The model is deliberately tiny. The goal is to study deletion, not to produce good text.
- Bit-for-bit equality is only expected on the same machine with the same library versions.
- "Never saw the user" means a model trained with the same shards and procedure, not a single model trained on all the remaining data.
- Matching hashes show that the deletion algorithm is correct. They do not prove to an outsider that I actually ran it, a problem analyzed by [Thudi et al.](https://arxiv.org/abs/2110.11891)
