# Gloss: the web app

Gloss is the web interface to the `/v1` product API ([docs/API.md](../docs/API.md)). People ask questions about their own documents and see where each sentence of the answer comes from.

## How an answer reads

An answer is set like a proofread page:

- **Solid green underline.** A cited passage states the sentence. The small number after it opens the source.
- **Wavy ochre underline.** No passage states the sentence. The margin note says so, and why.
- **Margin notes.** On wide screens, each note sits level with its sentence and names the document and section. Hover a sentence or a note to light up the pair.
- **Source drawer.** Shows the cited passage between the passages before and after it. The sentences that back the claim are marked, and "Cited for" lists the answer sentences that rely on the source.
- **Status stamp.** An answer that is not plainly answered says why: *Not answered*, *Sources disagree*, *Corrected* (with the first draft available) or *Needs a clearer question*.

While an answer is being worked out, a progress trail shows each search and check as it happens. The trail comes from the server-sent events of `POST /v1/kb/{id}/ask` and never includes prompts or evidence text. Afterwards, "How this was answered" summarises searches, model calls, sources, time and each check's decision.

## Pages

| Page | Route | What it does |
| --- | --- | --- |
| Sign in | `/connect` | Sign in with email and password, create an account when the server allows sign-up (`GET /v1/auth/options`), or paste an access key. Shown only when the server has `AUTH_ENABLED=true` and nothing valid is stored. Also explains the two marks. |
| Overview | `/` | Ask the current knowledge base straight away. Shows recent questions, knowledge bases and server health (`/ready`). On a new server, it shows a three-step start instead. |
| Knowledge bases | `/library` | Knowledge bases grouped by workspace. Create one in a chosen workspace (`?new=1` opens the form, `?workspace=` picks the workspace), and open them. |
| Documents | `/kb/:id` | Drag-and-drop upload with per-file progress and checks for type, size and empty files. Reading status refreshes every 1.5 s until done. Open a document to see its passages, stated links and processing history. Also: try again, read again, remove, rename and delete the knowledge base (you type its name to confirm), and edit answer settings. |
| Ask | `/kb/:id/ask[/:conversation]` | Conversations sidebar (rename, delete), streamed answers, follow-up questions, limiting the answer to chosen documents, stopping an answer, copying with sources, rating, and reporting a claim. |
| Map | `/kb/:id/map` | Named things and their links (vis-network, loaded on demand). Find a name, show only links a passage states, and read the sentence behind each link. |
| Search passages | `/kb/:id/search` | What retrieval returns for a query, without calling the model: rank, origin, score and its breakdown, and the links in each passage. |
| History | `/history` | Every question you asked, filtered by knowledge base and outcome. |
| Workspaces | `/workspaces`, `/workspaces/:id` | Your workspaces and your role in each. Owners add and remove members, change roles, rename and delete; anyone can leave a shared workspace. |
| Account | `/account` | Who you are, your workspaces, password change (other devices are signed out), and your own access keys. |
| People | `/admin/users` | Admin. Add a person (the first password is shown once), change the server role, disable, set a new password, erase (optionally with their personal knowledge bases). |
| Audit log | `/admin/audit` | Admin. Sign-ins, account and access changes, deletions and refused requests, filtered by area and outcome; what retention keeps, and a purge. |
| Review queue | `/admin/review` | Admin. Open and closed reports, with the claim marked in the answer, the cited sources and a review note. Also ratings. |
| Access keys | `/admin/keys` | Admin. Create keys (each is shown once, with a copy button) and revoke them. |
| Traces and model | `/admin/traces` | Admin, and only when the server has debug routes on. Model usage, a live model check, and each answer's events, prompts, loop steps and response. |
| Research lab | `/lab/*` | Admin. The Phase 1–3 research pages, unchanged, on the legacy endpoints. |

The menu adapts to the caller from `GET /v1/me`. Members see no admin pages, and opening one directly says that an admin key is needed. Inside a knowledge base, the controls follow the caller's role in its workspace: viewers read and ask, editors also upload, re-read and rename, owners also delete.

## Design

| Token | Value | Used for |
| --- | --- | --- |
| paper | `#F2F3EF` | page background |
| sheet | `#FBFBF8` | panels, drawers, tables |
| ink | `#1C2333` | text, primary buttons |
| graphite | `#5A6170` | secondary text |
| rule | `#D5D8D0` | borders and dividers |
| viridian | `#1F7A6B` | stated by a source, focus ring |
| ochre | `#A8730F` | no source states it, work in progress |
| madder | `#A3383C` | not answered, disagreement, errors, destructive actions |

Fonts are self-hosted through `@fontsource-variable`: Literata for reading (answers, passages, headings) and Schibsted Grotesk for the interface. The three accents carry meaning only and are not used for decoration.

Motion is kept to two things: the marks draw in when a new answer arrives, and the progress trail grows step by step. Both are switched off under `prefers-reduced-motion`.

Accessibility:

- A skip link.
- A visible focus ring.
- Escape closes drawers, dialogs and menus.
- `aria-live` on the progress trail, uploads and toasts.
- Every icon button has a label.

On narrow screens, the menu becomes a slide-in panel and the margin notes move below the answer.

## Errors

Every error is shown in the interface's voice, saying what happened and what to do next. Where the server gave one, its request id is shown as a reference.

| Situation | What the user sees |
| --- | --- |
| The backend is down, directly or behind the proxy | "The server is not answering", with a Try again button |
| 401 (signed out, session expired, wrong key, or key revoked while the app is open) | The sign-in page, with the reason |
| 403 | "You do not have access to this. Ask the workspace owner or an admin." (for example, a viewer trying to change something) |
| 404 | "It may have been removed" |
| 409 | The server's message, for example "you already reported this answer" |
| 429 | The wait time from `Retry-After` |
| 5xx, or a model error inside the stream | The message and a Try again button; the question is kept |
| Unsupported, empty or oversized upload | Rejected before upload, with the reason |

Queries are not retried on 4xx answers.

## Code

```
src/lib/api.ts          /v1 client: key, error decoding, upload with progress (XHR), SSE reader (fetch stream)
src/lib/session.tsx     GET /v1/me, connect/disconnect, the current knowledge base
src/lib/queries.ts      react-query hooks; document list polls while reading
src/lib/marks.ts        splits an answer into marked sentences
src/lib/format.ts       plain-language wording for statuses, reasons and progress
src/components/Shell.tsx        menu, knowledge base switcher, mobile panel
src/components/ui.tsx           stamp, empty/loading/error states, drawer, dialog, confirm, toasts, fields
src/components/answer/          Turn (one question and answer), MarkedAnswer, SourceDrawer
src/pages/                      one file per page; admin/ and lab/ below
```

## Run

```bash
npm install
npm run dev      # http://localhost:3000; /api is proxied to http://localhost:8000
npm run lint     # ESLint, no warnings allowed
npm run build    # type check and production build into dist/
```

`VITE_API_URL` sets the API base and defaults to `/api`. The Docker image serves `dist/` with nginx and proxies `/api/` to the backend, with buffering off so streamed answers arrive event by event.
