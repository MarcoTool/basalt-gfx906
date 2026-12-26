# dsh client: reference configuration

Reference files for using [dsh](https://www.npmjs.com/package/@deepseek-ai/dsh) as a client of Basalt with long,
screenshot-heavy conversations. They were tested with **dsh 0.3.0-alpha.1**. dsh changes often and its config keys
and entry ids may change between releases, so treat these as examples to adapt, not as a maintained integration.

## What it solves

dsh resends every retained screenshot as base64 on every request and, once its image budget is exceeded, replaces
the oldest screenshots with a text placeholder. Those screenshots sit near the start of the conversation, so each
replacement changes the prompt prefix and Basalt has to prefill the whole conversation again (minutes for a
context of several hundred thousand tokens). Separately, dsh and Node's HTTP client give up after 300 s without
response headers or stream data, which a long prefill can exceed. The files here keep the prefix stable (dsh no
longer drops images, and for models listed in `--path-models` each image is uploaded once and sent as a server-side
file path) and raise those timeouts.

## Components

| File | Runs on | Purpose |
|---|---|---|
| `imgproxy/imgproxy.py` | client machine | OpenAI-compatible relay between dsh and the gateway (or Basalt). For models listed in `--path-models`, uploads each `data:` image once to imgstore and replaces it with its path on the server; for other models keeps base64 and drops old images in steps. Relays responses and SSE streams chunk by chunk. |
| `imgstore/imgstore.py` | Basalt server | Content-addressed image store: `PUT /img/<sha256>.<ext>` (body must hash to the name), `HEAD` to check. Prunes files not uploaded or checked for 30 days. |
| `imgstore/imgstore.service` | Basalt server | systemd unit template for imgstore. |
| `dsh/cordis.patch.example.yml` | client machine | dsh profile patch: provider pointing at imgproxy, image budget, timeouts, reasoning levels, model entry. |
| `dsh/undici-timeout.mjs` | client machine | Preloaded into dsh's Node process; raises the global undici header/body timeouts. |
| `launch/run-dsh.sh`, `launch/run-dsh.ps1` | client machine | Example launchers: start imgproxy if needed, preload the shim, run `dsh`. |

All Python is standard library only.

```
dsh --> imgproxy (127.0.0.1:8082) --> gateway (:4000) or Basalt (:8080)* --> Basalt
            |                                                                  |
            +-- PUT /img/<sha256>.<ext> --> imgstore (:8081) --> STORE_DIR <----+ reads the path
```

Ports are placeholders; every one is configurable. \* Connecting imgproxy to Basalt directly from another machine
needs Basalt to listen on a reachable address and `--image-dir` (see step 1).

## Setup

Run the commands below from `clients/dsh/` in your checkout.

1. **Basalt.** Use the `docker run` in [docs/gfx906/building.md](../../docs/gfx906/building.md), section 7. It
   already sets vision (`--vision dynamic`, `BASALT_MIXED_IMAGES=1`), the on-disk image embedding store
   (`BASALT_VISION_STORE`, `BASALT_VISION_STORE_GB`), `BASALT_PARK_FLOOR_MIB` and the conversation disk cache
   (`--conversation-cache-disk-mib`, `--conversation-cache-dir`). Add the image store mount and tell Basalt where it is:

   ```
   -v /var/lib/imgstore:/var/lib/imgstore:ro \
   -e BASALT_IMGSTORE_DIR=/var/lib/imgstore
   ```

   - `BASALT_VISION_STORE` keeps each image's encoder output on disk by content key, so images already inside the
     cached prefix cost nothing on later requests. With
     `BASALT_IMGSTORE_DIR` set, an image path of the form `<dir>/<sha256>.<ext>` is keyed by its file name, so the
     file is read only when its embedding is not yet in `BASALT_VISION_STORE` (`serve/engine/vision.py`,
     `_IMGSTORE`). Without it, or for any other directory, each file is read on every request to compute its key.
     `BASALT_IMGSTORE_DIR`, `IMGSTORE_DIR` and imgproxy's `--store-dir` must name the same directory.
   - The conversation disk cache lets a long conversation resume without a full prefill after a restart or a
     branch switch.
   - Basalt reads local image paths only for requests it can prove come from the same machine (loopback peer, no
     forwarding headers, loopback `Host`; `serve/security.py`, `remote_reason`). Add `--image-dir <store dir>`
     unless the request that reaches Basalt comes from the same machine with no forwarding headers and a loopback
     `Host`, for example when the gateway or imgproxy runs on another machine or the gateway adds forwarding headers.
   - If Basalt runs in a container, mount the store directory at the **same path** inside it (read-only is enough).

2. **imgstore** on the Basalt server:

   ```
   sudo mkdir -p /opt/imgstore /var/lib/imgstore && sudo cp imgstore/imgstore.py /opt/imgstore/
   sudo chown YOUR_USER: /var/lib/imgstore    # the User= of imgstore.service
   # edit imgstore.service: User, IMGSTORE_DIR, IMGSTORE_PORT, IMGSTORE_ALLOW (the client machine's IP), IMGSTORE_MAX_GB
   sudo cp imgstore/imgstore.service /etc/systemd/system/
   sudo systemctl daemon-reload && sudo systemctl enable --now imgstore
   ```

   Environment: `IMGSTORE_DIR` (default `/var/lib/imgstore`), `IMGSTORE_HOST` (`0.0.0.0`), `IMGSTORE_PORT` (`8081`),
   `IMGSTORE_ALLOW` (comma-separated client IPs, default `127.0.0.1`), `IMGSTORE_KEEP_DAYS` (`30`), `IMGSTORE_MAX_GB`
   (`20`; past it uploads get 507 and imgproxy sends that image as base64 instead).

   Files not uploaded or checked (`HEAD`) for `IMGSTORE_KEEP_DAYS` are pruned. imgproxy checks each image only once
   per process, so for a conversation that outlives this period, restart imgproxy or raise `IMGSTORE_KEEP_DAYS`.

3. **imgproxy** on the client machine. Each option also reads an environment variable:

   | Option | Env | Default | Meaning |
   |---|---|---|---|
   | `--listen` | `IMGPROXY_LISTEN` | `127.0.0.1:8082` | where dsh connects |
   | `--upstream` | `IMGPROXY_UPSTREAM` | required | `http://HOST:PORT` of the gateway or Basalt |
   | `--store-url` | `IMGPROXY_STORE_URL` | required | imgstore base URL, e.g. `http://SERVER:8081/img/` |
   | `--store-dir` | `IMGPROXY_STORE_DIR` | `/var/lib/imgstore/` | the store directory as Basalt sees it |
   | `--path-models` | `IMGPROXY_PATH_MODELS` | `deepseek` | comma-separated substrings of model names whose images become paths; add more for other models served by Basalt, whose upstream must be able to read the store directory |
   | `--keep-paths` | `IMGPROXY_KEEP_DS` | `0` | path models: keep only the newest N images, `0` keeps all |
   | `--keep`, `--step` | `IMGPROXY_KEEP`, `IMGPROXY_STEP` | `40`, `30` | other models: base64 is kept; once `keep` images are present the oldest are dropped in whole steps of `step` |
   | `--timeout` | `IMGPROXY_TIMEOUT` | `3600` | upstream socket timeout, seconds |
   | `--max-body-mib` | `IMGPROXY_MAX_BODY_MIB` | `4096` | larger request bodies get 413; base64 makes a body about 4/3 of dsh's `maxRequestImageBytes` |
   | `--log` | `IMGPROXY_LOG` | `imgproxy.log` in the system temp directory | log file |

   To test it by hand (runs in the foreground; leave it running, or skip this and use the launcher in step 6):

   ```
   python3 -I imgproxy/imgproxy.py --upstream http://SERVER:4000 --store-url http://SERVER:8081/img/
   ```

4. **dsh profile.** Merge the entries of `dsh/cordis.patch.example.yml` into your profile's `cordis.patch.yml`
   (`~/.dsh/profiles/<profile>/cordis.patch.yml` in 0.3.0-alpha.1) and set the API key variable named by `apiKeyEnv`
   in dsh's `.env` (`~/.dsh/.env`). These locations may move between releases. The model `id` must match the model
   name the upstream serves.

5. **Timeout shim.** Preload `dsh/undici-timeout.mjs` with `NODE_OPTIONS=--import=...` (a `file:///` URL on
   Windows). It loads undici from dsh's own install: from `DSH_UNDICI` if set (for example
   `$(npm root -g)/@deepseek-ai/dsh/node_modules/undici`), otherwise relative to the real path of the running dsh
   script. Other Node processes that inherit `NODE_OPTIONS` and cannot resolve undici are left unchanged.
   `DSH_HTTP_TIMEOUT_MS` overrides the 20-minute default.

6. **Run.** The launchers in `launch/` start imgproxy in the background if nothing listens on its port, preload the
   shim and run `dsh` with your arguments (for example the profile name from step 4). They pass imgproxy no options,
   so `IMGPROXY_UPSTREAM` and `IMGPROXY_STORE_URL` must be set in the environment; the launchers stop with a message
   if they are not.

   ```
   IMGPROXY_UPSTREAM=http://SERVER:4000 IMGPROXY_STORE_URL=http://SERVER:8081/img/ ./launch/run-dsh.sh <dsh args>
   ```

   ```
   $env:IMGPROXY_UPSTREAM = "http://SERVER:4000"; $env:IMGPROXY_STORE_URL = "http://SERVER:8081/img/"
   powershell -ExecutionPolicy Bypass -File launch\run-dsh.ps1 <dsh args>
   ```

## dsh keys and why

| Key (`llm-pi-ai` provider) | Value | Why |
|---|---|---|
| `baseURL` | `http://127.0.0.1:8082/v1` | requests go through imgproxy |
| `timeoutMs`, `streamIdleTimeoutMs` | `1200000` | dsh's defaults (300 s) cancel requests whose prefill takes longer than five minutes before the first token |
| `maxRequestImages`, `imageOffloadCountQuantum`, `maxRequestImageBytes`, `requestImageBudgetCount` | very large (`maxRequestImageBytes` 2,000 MiB, below imgproxy's body limit) | dsh never drops or offloads old screenshots itself, so the prompt prefix stays the same; old images leave only when dsh compacts the conversation (its summary request is a prefix of the conversation and hits the cache) |
| `models[].input` | `[ text, image ]` | enables image input for the model in dsh |
| `models[].contextWindow` | `1048576` | Basalt's `--max-context` for this model |
| `models[].reasoningEfforts` | `none`, `10` ... `100` | Basalt accepts `none` or an integer 1-100 as `reasoning_effort` (`serve/frontend.py`, `effort_kwargs`); dsh's menu has at most seven levels |
| `reasoning` | `high` | level selected for a new conversation |

The undici shim is needed in addition to `timeoutMs`: a gateway that sends response headers only after the first
token arrives otherwise hits Node's own 300 s `headersTimeout`.

## Caveats

- Tested with dsh 0.3.0-alpha.1 only. Key names, entry ids (`llm-pi-ai`, `agent-default-model`) and image-budget
  behaviour may differ in other releases; check dsh's upgrade notes when updating.
- **imgstore has no authentication.** Anyone in `IMGSTORE_ALLOW` can write files (up to 32 MiB each, names must match
  their SHA-256) into the store directory, up to `IMGSTORE_MAX_GB` in total, and probe which images exist. An IP allow-list is not authentication. Set
  `IMGSTORE_HOST` to the interface the client uses (for example a VPN address) rather than `0.0.0.0`, keep the
  allow-list to the client machine and loopback, and do not expose the port beyond a trusted network.
- imgproxy listens on loopback by default and has no authentication either; it forwards the client's
  `Authorization` header unchanged.
- The image embedding cache is keyed on image content only. Clear both the vision store and the conversation cache
  directories when you switch model files.
