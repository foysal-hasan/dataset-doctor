# Dataset doctor

Find duplicates, leaks between splits and wrong labels in your training data, and fix them.

![Likely wrong labels in a dataset, with the text and the proposed fix](docs/images/main.png)

## What it does

Dataset doctor checks labelled texts before you train or test a classifier on them. It is for people who keep a
table with one text and one label in each row, and want to know what is wrong with it.

It finds:

- rows without a text or label
- one label in several spellings
- the same text in two splits, which makes a model look better than it is
- exact duplicates, and copies with different labels
- texts that are nearly the same
- labels that are probably wrong
- labels that are rare, and splits with a different mix of labels

Most findings come with a fix that you accept or reject, one by one or a whole kind at once. Then you download the
cleaned file, and a list of every change with its reason. Your own file is not touched.

Fixes for missing values, spelling variants, exact copies and texts in two splits are accepted from the start. Near
duplicates and wrong labels are never accepted without you.

## How it works

```
CSV or JSONL ──► compare exact texts: missing, spelling, copies, leaks
        │
        ├──► compare all texts by their letters: near duplicates
        │
        └──► five times: learn labels from four fifths of the rows, predict the rest
                    │
                    ▼
             rows whose label the model doubts
                    │
                    ▼
        findings ──► your decisions ──► cleaned file and list of changes
```

For exact copies, case and punctuation do not matter. Symbols such as emoji do. When the same text is in training and
test data, the test copy stays.

For labels, a small model (word counts and logistic regression) predicts each row without having seen it or a similar
text. A label is reported when the model prefers another one at least as strongly as it usually does for rows that
carry it. If the model is hardly better than always guessing the largest label, nothing is reported, and the page says
so.

## Where AI is used, and how it is checked

All checks run on the server without a language model. The small model above is trained on your data for one check and
then thrown away.

For a likely wrong label you can ask Claude for a second opinion. It sees the text and the list of labels, but not the
current label or the suggestion. Code checks that the answer is one of the labels, and that the quoted words are in the
text. Otherwise the answer is shown as rejected. An opinion never changes data. Without an Anthropic key, only this
button does not work.

## How good it is

Measured on 12 generated sets of about 315 support messages, with 12 labels in each changed on purpose:

- 125 of the 144 wrong labels were found.
- None of the reports was wrong.

```sh
uv run pytest -q -s tests/unit/test_dataset_doctor.py -k wrong_labels
```

These messages are synthetic and follow a few sentence patterns, which makes the task easy. Expect fewer hits and wrong
reports with real texts, vague labels or small classes. Read each text before you accept.

Live model output has not been tried, so the quality of the second opinion is not known.

## Try it with the API

```sh
curl http://127.0.0.1:8000/api/v1/dataset-doctor/datasets -H "Authorization: Bearer $KEY" \
  -F file=@library-messages.csv -F text=message -F label=topic
```

```json
{"id": "01a2a698-7c8b-75c4-9fe8-43e4c0104102", "name": "library-messages.csv", "status": "checking", "rows": 435, ...}
```

```sh
curl "http://127.0.0.1:8000/api/v1/dataset-doctor/datasets/$ID/findings?kind=label_error&limit=1" \
  -H "Authorization: Bearer $KEY"
```

```json
[{"kind": "label_error", "message": "Labelled access (0%), but reads like fees (99%).", "rows": [240],
  "relabel": {"240": "fees"}, "accepted": false, "revision": 0,
  "excerpts": [{"row": 240, "text": "I already paid the fine for last month's books?", "label": "access", "split": "train"}], ...}]
```

```sh
curl http://127.0.0.1:8000/api/v1/dataset-doctor/datasets/$ID/changes.csv -H "Authorization: Bearer $KEY"
```

```
row,action,reason,from,to
69,relabel,label_spelling,Access,access
171,relabel,label_spelling,Access,access
```

The dataset in these examples is invented. `POST /datasets/sample` adds another invented one.

## Limits

- UTF-8 CSV with commas, or JSONL, up to 5 MB and 20,000 rows. The free plan keeps 500 rows over all datasets, the
  team plan 5,000 and the business plan 20,000.
- One text and one label in each row. Several labels for a row, scores and free answers are not supported.
- Two datasets of an organization are checked at a time. 19,000 rows of 30 words took 84 seconds on a busy laptop.
  After 4 minutes the search for near duplicates and wrong labels stops, and the page says so.
- Labels are checked when at least two labels have five different texts each, for up to 50 labels.
- Label checking learns from words between spaces. For Chinese, Japanese and Thai, expect the page to say that the
  model could not learn. The other checks work in every script.
- Texts that differ only in punctuation count as copies: “nice :)” and “nice :(”, or “C#” and “C”. Reject the fix, or the
  whole kind, if punctuation matters in your data.
- The 2,000 most similar pairs are listed. Similarity compares letters, not meaning.
- “Test” is recognized by the name of the split: `test`, then `val`, `dev` or `eval`. Other names count as training.
- Row numbers start at 0 and do not count the header.

## Data and privacy

The uploaded rows, the findings with the start of each text, and the decisions are stored until someone deletes the
dataset. Everyone in the organization can see them, decide and delete. The email address of the person who added a
dataset or decided is kept with it. Deleting removes everything at once. A file that could not be checked is deleted
immediately, and only its name and the reason stay. Daily backups keep a copy for 14 more days.

Nothing is sent to Anthropic unless you ask for a second opinion. Then the one text and your list of labels are sent.


## Run it on your computer

Needs [uv](https://docs.astral.sh/uv/) and Docker or Podman.

```sh
uv sync
deploy/dev.sh up                                                        # database, Redis, migrations
uv run uvicorn --factory entrypoints.api:create --port 8000 --reload    # http://127.0.0.1:8000
uv run platform-worker                                                  # in a second terminal
```

Sign up on the page. Without a mail server, the link to confirm your address is printed in the worker's log.
Everything except the AI features works without a key. To switch them on, set `ANTHROPIC_API_KEY` for the worker.

## Put it online

```sh
deploy/setup.sh                 # asks for domain, email and AI settings; creates passwords
deploy/deploy.sh --monitoring   # builds, backs up, migrates and starts everything with HTTPS
```

One server with 2 CPUs and 4 GB memory is enough to start. [docs/OPERATIONS.md](docs/OPERATIONS.md) covers the first
deployment, updates and undoing them, backups and restore, and what to do when something is wrong.

## What it comes with

| Part | What it does |
|---|---|
| Accounts | Sign-up, email confirmation, password reset, teams with roles, API keys, history |
| Separate customers | Every query names the customer, and Postgres row-level security enforces it again |
| AI spending limits | Per customer and for the whole service, reserved before each call |
| Background jobs | A queue in Postgres, saved together with the change that needs it |
| Monitoring | Grafana dashboard, Prometheus, and warnings by email: errors, speed, jobs, AI cost, database, disk, backups |
| Backups | Every day, checked when they are made, with a tested restore script |
| Build | GitHub checks lint, types and all tests against real Postgres and Redis, then publishes the image |

## Code

```
src/
  products/dataset_doctor/
    domain/             rules and calculations, without any framework
    application/        use cases, and the interfaces they need
    infrastructure/     Postgres and other outside systems
    api/  web/          HTTP routes, pages
  foundation/           accounts, limits, jobs, AI access, in the same layers
  entrypoints/          API server, worker, operator's commands
migrations/  deploy/  tests/  docs/
```

- [API](docs/API.md): every route. A running service describes each field at `/docs`.
- [Architecture](docs/ARCHITECTURE.md): how the parts work together, and why.

```sh
uv run ruff check . && uv run mypy && uv run pytest -q -n 4    # needs deploy/dev.sh up
```

## Not included

- Payments. Plans exist and are enforced; an operator sets them with `platform-admin set-plan`.
- Terms of service and a privacy policy. You need both before you take customers. Customers' texts are sent to
  Anthropic for the AI features, so name it as a processor of their data.
- Two-factor sign-in, single sign-on, and running on more than one server without changes to `compose.yaml`.

This repository is generated from a larger one that shares the foundation between products.
