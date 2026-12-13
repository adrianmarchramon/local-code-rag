# Publication checklist

Publishing is irreversible: a pushed commit, a public repository, a post or a video can be
copied before it is taken down. The owner does every step; nothing here is automated, and the
assistant never publishes.

## 1. What must never be published

- [ ] `eval/`: only what is already versioned and meant to be. Never the private golden files,
      references, review directories, run directories or raw records (`git ls-files eval/`
      lists what is tracked; `git check-ignore -v` explains what is not).
- [ ] `data/`: no index, no vector store (`git ls-files data/` prints nothing).
- [ ] `.env`: it holds the path of your repository (`git check-ignore -v .env` names the rule
      that ignores it).
- [ ] No secrets: `git log -p | grep -inE "token|secret|password|api[_-]?key"` finds only test
      fixtures and documentation.
- [ ] No absolute home paths or user names in tracked files
      (`git grep -n "/home/"` finds only the documented exceptions).
- [ ] The corpus: no file, snippet, question or answer from `~/repos/project-to-index` in the
      README, the GIF, the video, the post or the screenshots.

## 2. The repository

- [ ] `make check` is green and `make check-fingerprint` prints `RESULT: OK`.
- [ ] `make test-docker` is green on this machine.
- [ ] From a fresh clone (`git clone` into a new directory): `make docker-prepare REPO=…` and
      `docker compose up` work as the README says, on a repository you may show.
- [ ] Every link in the README opens; the Mermaid diagram renders on the hosting site.
- [ ] `TODO(user)` is gone from the README (motivation, learnings, GIF), or deliberately kept.
- [ ] `docs/demo.gif` is at most 5 MB and shows only a repository you may show.
- [ ] The licence (`LICENSE`, MIT) and its copyright line are what you want.
- [ ] The tag for the closure exists locally and points to the right commit before you push it.

## 3. The video and the post

- [ ] Recorded on a repository you may show; no notifications, history, user name, host name or
      home path in any frame (see `docs/video_script.md`).
- [ ] Every figure in the post matches the README and its source (times on a CPU, the RAGAS
      table with its limits, the verdict `no_demonstrated_improvement`).
- [ ] The post does not claim more than the README: no "no container can reach the internet"
      (the UI container has a route out and makes no use of it), no GPU or arm64 support.
- [ ] Read once more the next day before publishing.

## 4. After publishing

- [ ] The public page shows the README, the diagram and the GIF as expected.
- [ ] Nothing in the published history needs to be rewritten; if it does, stop and decide
      before anyone forks it.
