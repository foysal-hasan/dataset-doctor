# API of Dataset doctor

Create a key on the account page and send it as `Authorization: Bearer <key>`. Errors have a `code` and a `message` that can be shown to people. A running service describes every field at `/docs`.

| Status | Meaning |
|---|---|
| 202 | Accepted; the result follows in the background |
| 401, 403 | Not signed in, or not allowed |
| 402 | A limit of the plan is reached |
| 404 | Not found, also for things of other customers |
| 409 | Somebody else changed it first |
| 422 | The input cannot be used; the message says why |
| 429 | Too many requests; `Retry-After` says how long to wait |

## Dataset doctor

| Route | What it does |
|---|---|
| `POST /api/v1/dataset-doctor/datasets` | A CSV or JSONL file with one labelled text in each row, up to 5 MB and 20,000 rows. It is checked in the background: read the dataset until its status is no longer `checking`. |
| `GET /api/v1/dataset-doctor/datasets` | The newest first. Continue with `before` and the last id. |
| `POST /api/v1/dataset-doctor/datasets/sample` | Invented support tickets with mistakes in them, to try the product with. |
| `GET /api/v1/dataset-doctor/datasets/{dataset_id}` | The status, the report, and how many findings of each kind there are and are accepted. |
| `DELETE /api/v1/dataset-doctor/datasets/{dataset_id}` | Deletes the uploaded rows and all findings. |
| `GET /api/v1/dataset-doctor/datasets/{dataset_id}/findings` | The findings of one kind or of all kinds, each with its rows, its fix and the start of its texts. |
| `GET /api/v1/dataset-doctor/datasets/{dataset_id}/findings/{finding_id}` | One finding, with its newest `revision` and its AI opinion if there is one. |
| `PUT /api/v1/dataset-doctor/datasets/{dataset_id}/findings/{finding_id}` | Accept or reject the fix. Your data only changes in the file that you download. |
| `PUT /api/v1/dataset-doctor/datasets/{dataset_id}/kinds/{kind}` | Accept or reject every fix of one kind. |
| `POST /api/v1/dataset-doctor/datasets/{dataset_id}/findings/{finding_id}/opinion` | Sends the text and the list of labels to the AI, without the current label. Read the finding until `opinion_status` is no longer `working`. An opinion never changes data. |
| `GET /api/v1/dataset-doctor/datasets/{dataset_id}/preview` | What the accepted fixes change. |
| `GET /api/v1/dataset-doctor/datasets/{dataset_id}/cleaned` | The data with the accepted fixes, in the format of the upload. All other cells are unchanged, so a text that starts like a formula can run in a spreadsheet. |
| `GET /api/v1/dataset-doctor/datasets/{dataset_id}/changes.csv` | Every row that the accepted fixes delete or relabel, and why. |

## Sign in

| Route | What it does |
|---|---|
| `POST /api/v1/auth/register` | Create an account and an organization. Always answers the same, also when the address is known. |
| `POST /api/v1/auth/verify` | Confirm an email address with the token from the message. |
| `POST /api/v1/auth/login` | Sign in and get the session cookie. |
| `POST /api/v1/auth/logout` | End this session. |
| `POST /api/v1/auth/request-reset` | Send a link for a new password, if the account exists. |
| `POST /api/v1/auth/reset` | Choose a new password with the token from the message. Ends every session. |
| `POST /api/v1/auth/accept-invitation` | Join an organization with the token from the invitation. |

## Account

| Route | What it does |
|---|---|
| `GET /api/v1/account/me` | Who is signed in, and for which organization. |
| `GET /api/v1/account/members` | The people in your organization. |
| `POST /api/v1/account/invitations` | Invite somebody by email. Needs the admin role. |
| `DELETE /api/v1/account/members/{user_id}` | Remove somebody from your organization. Needs the admin role. |
| `GET /api/v1/account/api-keys` | Your organization's API keys, without the keys themselves. |
| `POST /api/v1/account/api-keys` | Create a key for your own programs. It is shown only once. |
| `DELETE /api/v1/account/api-keys/{key_id}` | Make a key useless at once. |
| `GET /api/v1/account/ai-usage` | AI cost of your organization this month, and its limit. |
| `GET /api/v1/account/history` | The latest 100 changes to members, keys and plan. |
| `GET /api/v1/products` | The products of this service. |
