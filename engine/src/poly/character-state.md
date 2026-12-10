# Experimental Gemma 4 KV state shell

Run `strata-poly --model MODEL.gguf --state-shell --kv fp16 --max-context 512 --prompt-batch 64`.
The shell owns one sequence, reads one command per line, and writes status to stdout.
It accepts token IDs, so the caller must use the tokenizer and chat template for the
checkpoint being tested. Logs go to stderr. Cache writes are allowed between draft windows.

| Command | Operation |
|---|---|
| `append ID,ID,...` | Evaluate a chunk and advance the sequence. |
| `state.snapshot NAME LAYER POSITION k\|v` | Read a raw cache row and save it under a name. |
| `state.learn NAME BASE DONOR` | Subtract two aligned snapshots after decoding both to floats. |
| `state.define NAME FLOAT ...` | Import one flattened KV direction with native head order. |
| `state.set NAME LAYER POSITION k\|v ALPHA` | Add a scaled direction to an existing row. One row can be active at a time. |
| `state.release` | Restore the edited row's original bytes. Later rows retain the effects of earlier attention. |
| `state.reset` | Clear the live cache and replay the recorded token chunks without edits. |
| `state.reference` | Save the latest logits for a later comparison. |
| `state.compare` | Print maximum absolute logit difference against the saved reference. |
| `state.inspect` | Print cursor position, argmax, logit checksum, timing, and whether a row is edited. |
| `clear` | Clear the live sequence and replay history. Named directions and snapshots persist. |
| `quit` | Exit. |

Coordinates are zero-based and absolute. Sliding-window caches only support rows
still resident in the ring. K directions are measured after RoPE. In `int8k` the
K row is quantized and the V row is FP16. In `int8` both are quantized. The engine
encodes edited rows through its normal KV writer. Set with a zero coefficient
and release both preserve the exact stored bytes. Replaying a sequence preserves
its token history and uses the same chunk sizes. A reset cannot undo a change in
token IDs that a caller has already appended.

The checksums are diagnostics for same-process comparisons. The full logit scan
and synchronous row transfers contribute to the shell timings.

For several control rows, use `state.patch NAME LAYER POSITION k|v ALPHA`.
The shell retains up to 16 original rows. Repeating a patch at the same address
uses the original bytes as its base. Setting its coefficient to zero removes that
patch. `state.set` still clears the other active rows first. Use
`state.direction NAME` to export the float direction in a `STATE_DIRECTION` reply.

With `--draft-model`, the opt-in `spec ID EOS EOT` command evaluates a pending
token alongside one MTP proposal. It commits the proposal only if the target
argmax agrees and the token is not a stop marker. `STATE_SPEC ID ACCEPTED` reports
which proposal was considered. The caller must emit any accepted token before
using the new argmax. State changes take effect between commands, so a client
can turn speculation off when it needs single-token boundaries. The verified
window can use different matrix arithmetic. Loading MTP may also displace GPU
experts. Check generation equivalence before using it as a causal control.

For native contrast research, `state.contrast NAME BASE DONOR` allows snapshots
at different absolute positions only for V rows on the same layer. `state.mask
NAME SOURCE FIRST LAST` keeps a half-open range of flattened components and
sets the others to zero. Read the checkpoint's KV head geometry before using
the range as an attention-head selector. `state.score ID` returns the full-vocabulary
log probability of a specified next token without processing it. It reads the
latest forward or accepted speculative state and uses a stable log-sum-exp.

Use `state.replace NAME LAYER POSITION k|v ALPHA` to interpolate between
the saved row and a synthetic row defined by `state.define`. At weight one
the stored row comes entirely from the supplied vector. At zero the command
restores the original bytes. As with patches, release can restore the row but
does not rewind tokens evaluated while the replacement was active. This
edits an allocated position and does not add a position to the sequence.

After `state.reference`, `state.kl` returns the full-vocabulary next-token
KL(reference || current), in nats. Compare matching token prefixes. The
reference is process-local and survives clear until the next state.reference.
