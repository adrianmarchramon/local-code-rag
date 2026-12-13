# Post draft

A draft for the owner to rewrite and publish on their own accounts. Every figure comes from the
README or `docs/decisions.md`; check them again against those before publishing
(`docs/publication_checklist.md`). `TODO(user)` marks what only the owner can write.

---

## A code assistant that never sends your code anywhere

Cloud coding assistants are convenient, but many repositories cannot leave the machine—whether
for client confidentiality, security policy, or simply wanting full control over your own code. I
built this to see how far a genuinely local, CPU-only RAG assistant can go on an ordinary laptop
without giving up verifiable answers: every claim must cite a real file and line range, and
privacy must be proven by tests and packet captures rather than assumed.

**The problem.** Code assistants are useful, and most of them send your code to someone else's
servers. For a private repository, a client's code or anything under an NDA, that is often not
an option.

**What I built.** `local-code-rag` answers questions about one repository, with citations to the
file, the function and the lines. Everything runs on a laptop: a 7B code model
(`qwen2.5-coder`) through Ollama, a ChromaDB index, a FastAPI service and a Streamlit chat, in
Docker Compose.

**"Local" has to be proven, not promised.** The model and the API live on a Docker network with
no route out; the repository is mounted read-only; only the chat is published, on
`127.0.0.1`. The chat's container does have a route out (Docker needs it to publish a port), so
that one is held by configuration, and the tests capture its traffic during a question: zero
external packets. Downloads happen in a preparation step that announces each one, the large
ones only once, and then removes the network it used; every build also checks in with the
image registries.

**Small model, honest answers.** A 7B model on a CPU takes 1 to 3 minutes per answer. What it
gains in exchange is that it runs where the code is. To keep it honest, the prompt only allows
statements the retrieved snippets support, every claim carries its citation, and when the
snippets do not hold the answer, it says so.

**Measured, not assumed.** Retrieval, generation and RAGAS were each evaluated on questions and
references written by hand, with the decision rule fixed before looking at the numbers. That
rule turned down things that sounded better: hybrid search and a reranker each did worse than
plain vector search on some development question, so they stayed off. In the last phase, a
variant with more context did not show an improvement (the verdict:
`no_demonstrated_improvement`), so it was not adopted. The README says
what the RAGAS numbers mean and what they don't: the judge is the same 7B model, there are 18
questions, and nobody calibrated it against a human.

**What I learned.**

Measuring before assuming changed almost every design choice. Hybrid search, a cross-encoder
reranker, a larger 14B model, and a wider context window all looked better on paper, yet each
either introduced regressions on the development queries, pushed latency and swap too far, or
showed no measurable gain under pre-registered rules—so simpler vector retrieval with a 7B model
won on evidence. Enforcing real offline privacy also turned out to be much harder than
disconnecting a single client: native telemetry flags, registry contacts during cached builds, UI
IP lookups, and container network boundaries all had to be verified empirically with strace,
tcpdump, and positive controls.

**Try it.** Two commands on your own repository: `make docker-prepare REPO=/path/to/repo`, then
`docker compose up`.

**The code, the decision log and the evaluation:** https://github.com/adrianmarchramon/local-code-rag
