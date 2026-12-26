// Raises the HTTP header/body timeouts of Node's global undici dispatcher (default 300 s).
// A gateway that holds response headers until the first token arrives will otherwise be cut off
// during a long prefill. Preload with:  NODE_OPTIONS="--import=<file URL or path of this file>"
//
// undici is resolved from the dsh installation so the dispatcher matches dsh's own copy:
//   1. DSH_UNDICI: path to undici's entry file or package directory, if set
//      (e.g. "$(npm root -g)/@deepseek-ai/dsh/node_modules/undici")
//   2. otherwise, from the real path of the running script (process.argv[1], dsh's bin file)
// Processes that cannot resolve undici (e.g. other Node tools inheriting NODE_OPTIONS) are left unchanged.
// DSH_HTTP_TIMEOUT_MS overrides the timeout (default 1200000 ms = 20 min).
import { createRequire } from 'node:module';
import { realpathSync } from 'node:fs';
import { resolve } from 'node:path';

const ms = Number(process.env.DSH_HTTP_TIMEOUT_MS || 1_200_000);
let undici = null;
try {
  if (process.env.DSH_UNDICI) {
    undici = createRequire(resolve(process.cwd(), 'noop.js'))(resolve(process.env.DSH_UNDICI));
  } else if (process.argv[1]) {
    undici = createRequire(realpathSync(process.argv[1]))('undici');
  }
} catch (e) {
  if (process.env.DSH_UNDICI) console.error(`undici-timeout: cannot load DSH_UNDICI: ${e.message}`);
}
if (undici && undici.Agent && undici.setGlobalDispatcher) {
  undici.setGlobalDispatcher(new undici.Agent({ headersTimeout: ms, bodyTimeout: ms }));
}
