# User guide: Gloss

Gloss answers questions from documents you upload, and shows where every sentence of the
answer comes from. If your documents don't say something, Gloss says so instead of guessing.

A 1-minute demo of the whole flow is in [demo/gloss-demo.webm](demo/gloss-demo.webm). It was
recorded by the browser test (`python scripts/e2e_smoke.py --video docs/demo`) with the offline
test model.

## 1. Sign in

Open the address your admin gave you. Sign in with your email and password. Scripts, and the
very first sign-in on a new server, use **Use an access key** instead. If the server allows
sign-up, you can create an account yourself.

## 2. Make a knowledge base

A **knowledge base** is a set of documents you ask questions about together, for example "Plant
manuals" or "HR policies". Answers only ever use the documents in one knowledge base.

**Knowledge bases → New knowledge base**, give it a name, and pick a workspace:

- **Your personal workspace:** only you can see it.
- **A shared workspace:** its members see it too, depending on their role.

## 3. Upload documents

![Documents page](images/gloss-documents.png)

Drop files onto the page, or choose them: PDF, Word (.docx), Markdown or plain text, up to
25 MB each. Each file shows its status:

| Status | Meaning |
|---|---|
| Waiting | queued for reading |
| Reading | being split into passages and indexed |
| Ready | can be used in answers |
| Failed | couldn't be read, for example an encrypted or scanned PDF. Fix the file and use **Try again** |

**New version of a file:** upload it through the API with `replaces=<old document id>`
(`POST /v1/documents`, see [API.md](API.md)); the web app doesn't offer this yet. The old
version keeps answering until the new one is ready, then it is removed, so the two never
contradict each other. In the web app, remove the old file after the new one is Ready.

Open a document to see its passages, the links found in it, and its processing history.
**Remove** deletes it from all future answers and searches.

## 4. Ask

![An answer with its source](images/gloss-answer.png)

Type a question and press Enter. While Gloss works, a trail shows each search and check. The
answer is marked sentence by sentence:

| Mark | Meaning |
|---|---|
| Solid green underline and a number | a passage in your documents states this. Click the number to see it. |
| Wavy ochre underline | no passage states this; the margin says why. Don't rely on it. |

![The cited passage](images/gloss-source.png)

The source drawer shows the cited passage with the passages around it, the exact sentences
that support the claim, and every answer sentence that relies on it.

When there's no plain answer, a stamp says why:

| Stamp | What happened | What to do |
|---|---|---|
| **Not answered** | the documents don't contain enough to answer | check the right documents are uploaded and Ready, or rephrase |
| **Sources disagree** | two documents give different values; both are cited | decide which is current, and remove the outdated one (or replace it, see section 3) |
| **Needs a clearer question** | several things match ("the pump at the north site" when there are two) | name the one you mean; the answer lists the candidates |
| **Corrected** | the first draft included something the sources don't support, and it was removed | the draft is shown for reference |

**Follow-up questions** in the same conversation know what was asked before ("and when does it
close?"). Limit an answer to some documents with the documents selector under the question box.
**Copy with sources** copies the answer with its citations.

**How this was answered** shows the searches, model calls, sources and time, and what each
check decided.

## 5. When an answer is wrong

Use the thumbs to rate an answer, or **Report a claim** to flag one sentence as unsupported.
Reports go to the admins' review queue with the answer and its sources.

Tips that help answers:

- Write facts as full sentences that name both things ("Pump P-310 is installed at Larch Road
  station"). Facts only in a table cell, or two steps apart in different documents, are found
  less reliably.
- Use the exact codes and names your documents use: codes like `MP-101` are matched exactly.
- Ask one thing at a time.

## 6. Explore without asking

- **Search passages** shows what retrieval finds for a query, without the model: rank, score,
  and where each passage comes from.
- **Map** shows the named things in a knowledge base and the links between them. Click a link
  to read the sentence it came from.
- **History** lists every question you've asked, filterable by knowledge base and outcome.

## 7. Workspaces and roles

| Role | Can |
|---|---|
| Viewer | read documents, ask, search |
| Editor | also upload, re-read, rename |
| Owner | also delete, and add or remove members and change their roles |

Your conversations stay private to you, even in a shared workspace. **Account** is where you
change your password (other devices are signed out) and create access keys for scripts. A key
acts as you, never with more rights than you have.

## 8. Privacy

- Logs on the server contain ids, sizes and timings, not your questions or document text
  (unless the admin turns that on).
- Deleted documents are removed from the database, the vector index and the file store.
- Conversations are kept for the period your admin sets (`RETENTION_DAYS`).
