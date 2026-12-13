# Phase 8: the owner's checks (Gate 2)

What only the owner can do: a run from a clean clone on a repository of your choice, the capture
that needs `sudo` (criterion 5c), the GIF, and the two-minute key test. Report back only
aggregates: times, counts, exit codes, booleans. Never a question, an answer, code, a path inside
your repository or a raw capture.

Everything below uses your own Compose project, `local-code-rag`. The assistant's test project,
`lcr-test`, is separate and is deleted at the closure with your OK.

## 1. From a clean clone (DoD 1)

Commit first: a clone only carries what is committed.

```sh
make check-fingerprint                              # RESULT: OK
D=$(mktemp -d) && git clone "$PWD" "$D/local-code-rag" && cd "$D/local-code-rag"
time make docker-prepare REPO=/absolute/path/to/a/repository
docker compose up -d --wait && docker compose ps    # three services, healthy
```

`REPO` is another repository, not the clone itself: the preparation refuses this project's own
directory, one inside it or one containing it (H28). To index this project, clone it a second
time.

Note:
- the time of `make docker-prepare`, and whether it downloaded the models (your project
  downloads them once, 4.96 GB);
- the three `model …` lines (`as evaluated` or a warning);
- whether every step matched the README.

Expect `make docker-prepare` to connect to the image registries (Docker Hub, ghcr.io) on every
run, even when everything is cached: measured in B8, not explained (docs/decisions.md, 22.3).
That traffic is the host's own, outside the project's networks, so the capture in §2 does not
include it. It belongs to the preparation, not to run time.

## 2. The capture during a start and a question (criterion 5c)

Two terminals. In the first, after section 1, stop the stack (no `-v`) and print the clone's path:

```sh
docker compose down
echo "$D/local-code-rag"
```

In the second terminal, the capture. The variables set here exist only in this terminal, so the
summary in step 4 runs here too:

```sh
cd /the/path/printed/above
docker compose up --no-start                        # creates the two networks, starts nothing
SUBNETS=$(docker network inspect -f '{{range .IPAM.Config}}{{.Subnet}} {{end}}' \
    local-code-rag_internal local-code-rag_front)
FILTER=$(printf 'net %s or ' $SUBNETS | sed 's/ or $//')
C=$(mktemp -d)
sudo tcpdump -Z "$USER" -i any -nn -s 96 -w "$C/stack.pcap" "$FILTER"
```

`-Z "$USER"`: Ubuntu's `tcpdump` switches to its own `tcpdump` user before it writes the file,
and that user cannot enter `$C`; with `-Z` it writes as you. `-s 96` keeps the first 96 bytes of
each packet: the headers, and at most a few bytes after them. The summary below prints only
addresses, and the file is deleted at the end.

In the first terminal, while `tcpdump` runs:

1. `docker compose up -d --wait`;
2. in the browser, `http://127.0.0.1:8501`: one question of yours, wait for the answer;
3. **the positive control**, one TCP connection from a throwaway container on the front network,
   which must show up in the capture:

   ```sh
   docker run --rm --network local-code-rag_front --entrypoint bash local-code-rag-api:local \
       -c 'exec 3<>/dev/tcp/1.1.1.1/443' && echo control-connected
   ```

4. back in the second terminal, stop `tcpdump` (Ctrl+C) and summarise; this prints only counts
   by destination:

   ```sh
   SRC=$(printf 'src net %s or ' $SUBNETS | sed 's/ or $//')
   DST=$(printf 'dst net %s or ' $SUBNETS | sed 's/ or $//')
   INSIDE="($SRC) and ($DST)"
   echo "packets inside the project: $(tcpdump -nn -r "$C/stack.pcap" "$INSIDE" 2>/dev/null | wc -l)"
   echo "packets leaving it, by destination:"
   tcpdump -nn -r "$C/stack.pcap" "not ($INSIDE)" 2>/dev/null \
       | sed -n 's/.* > \([^ ]*\):.*/\1/p' | sort | uniq -c
   ```

**Expected:** many packets inside the project; outside it, only the control's connection, that
is `1.1.1.1.443` and its replies to the control container's own address (also in the front
subnet). The host's own multicast may also appear, sent from a bridge's gateway address (`.1`),
not from a container: `224.0.0.251.5353` (mDNS) and `239.255.255.250.3702` (WS-Discovery). At
Gate 2 these were 45 and 48 packets, most likely from the host's `avahi-daemon` and
`gvfsd-wsdd`; the host does not forward multicast (docs/decisions.md, 22.5). Any other destination is a finding: stop
and report it. Then delete the capture: `rm -r "$C"` (the file is yours, thanks to `-Z`).

The capture sees the containers' IP traffic. It cannot see names that Docker's resolver looks
up for the UI from the host; those are checked by `make test-docker` inside each container.

## 3. Listening sockets (criterion 5f)

```sh
ss -H -l -n -t | awk '{print $4}' | grep -v '^127\.' | grep -v '^\[::1\]' || echo "loopback only"
```

Compare with the same command after `docker compose down`: the stack adds `127.0.0.1:8501` and
nothing else.

## 4. The GIF

Record it as `docs/demo.gif` following `docs/video_script.md`, on a repository you may show, at
most 5 MB. Replace the README's `TODO(user)` comment with `![Demo](docs/demo.gif)`; then
`make check` verifies the size.

## 5. The key test (DoD 7)

F8-T3: an anonymous professional in the field, who had not seen the project, did it on
2026-12-13 (`docs/decisions.md`, 22.7).

A person who has not seen the project reads the README for two minutes and then brings the stack
up following it. Not an AI agent (the owner's decision, 2026-12-13): an agent's model may run in
the cloud, and it would see the answers and their citations. Time it with a stopwatch, not with
an agent that sees the screen or the UI: the 2026-12-13 reviewer used one, and the owner
accepted the run with that note because the answers were the reviewer's own. They index a
repository they may see, never this project's directory (the preparation refuses it, H28). Note:
did they understand what it does and why it is private (yes/no), the time to a first answer, and
every step where they hesitated.

## 6. Back to the assistant

Only:
- the times;
- the counts from section 2 (inside the project / leaving it, by destination);
- the `ss` result;
- the three `model` lines;
- yes/no answers;
- anything that did not match the README.

Then remove the clean clone (`rm -rf "$D"`) and run `make check-fingerprint` once more.
