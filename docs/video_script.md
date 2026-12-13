# Video script and GIF shot list

The owner records both. The video (2–3 minutes) is for promoting the project on the owner's own
accounts; the repository does not link it. The repository carries only the GIF,
`docs/demo.gif`, at most 5 MB (`tests/test_readme.py`).

**Before recording.**

- **Use a repository you may show.** Every frame shows code, paths and answers. Never record
  the private evaluation corpus, `eval/`, or anything under `data/`.
- **Show no secrets or personal data.** Close other windows and notifications; hide the
  terminal history, your username, the host name and your home path.
- **Record a real run.** No edited answers and no sped-up model without saying so on screen.
  On a CPU an answer takes 1 to 3 minutes; cut the wait and show a timer or a caption ("about
  90 s later, CPU only").

## Video (2–3 minutes)

| # | Time | Shot | Voice-over / caption |
|---|---|---|---|
| 1 | 0:00–0:12 | A terminal: `docker compose up`; three services turn healthy | "This is a code assistant that never sends your code anywhere. Everything you'll see runs on this laptop." |
| 2 | 0:12–0:25 | The browser on `http://127.0.0.1:8501`; the chat, empty | "It's a chat over one repository. The model, the index, the API and this UI are all local." |
| 3 | 0:25–0:45 | Type a question about the repository; the progress stages appear | "I ask how something works. First it searches the repository for the five most relevant snippets…" |
| 4 | 0:45–1:05 | Caption "≈ 90 s later, CPU only"; the answer streams in | "…then a 7B code model, running on the CPU, answers using only those snippets." |
| 5 | 1:05–1:30 | Expand the citations: file, symbol and line range; open one snippet | "Every claim points to its source: the file, the function, the lines. You can check it in one click." |
| 6 | 1:30–1:50 | Ask something the repository cannot answer; the assistant says it does not know | "When the snippets don't hold the answer, it says so instead of making something up." |
| 7 | 1:50–2:20 | The diagram from the README; highlight the internal network and the read-only mount | "The model and the API sit on a network with no route out. The repository is mounted read-only. The tests check that, during a question, nothing leaves the machine." |
| 8 | 2:20–2:40 | The README: the RAGAS table and the "What these numbers are not" paragraph | "It's evaluated with RAGAS, and the README says what those numbers do and don't mean." |
| 9 | 2:40–2:50 | The repository page; `make docker-prepare REPO=…` | "Two commands to run it on your own code. Link below." |

## GIF (for the README, at most 5 MB)

**Target:** 12–20 s, about 800 px wide, 8–10 fps, a limited palette, no audio. A shorter clip,
a smaller width or fewer frames brings it under 5 MB.

| # | Shot | Length |
|---|---|---|
| 1 | The chat with a question already typed; press Enter | 2 s |
| 2 | The stages, then a caption "≈ 90 s later (CPU)" | 3 s |
| 3 | The answer appears (cut the streaming down) | 4 s |
| 4 | Expand the citations: file, symbol, lines | 4 s |
| 5 | Hold on the expanded citation | 2 s |

**Check before committing it:** the file is at most 5 MB, every frame shows only the repository
you chose to show, and the README replaces its `TODO(user)` comment with
`![Demo](docs/demo.gif)` (the test then checks the size).
