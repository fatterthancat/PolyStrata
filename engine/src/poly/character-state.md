# Experimental Gemma 4 KV state shell

Run `strata-poly --model MODEL.gguf --state-shell --kv fp16 --max-context 512 --prompt-batch 64`.
The shell owns one sequence, reads one command per line, and writes status to stdout.
It accepts token IDs, so the caller must use the tokenizer and chat template for the
checkpoint being tested. Logs go to stderr. Draft and recording modes are unsupported.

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
