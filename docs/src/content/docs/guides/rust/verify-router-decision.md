---
title: Verify a static routing decision
description: Bind a public Stwo proof to the ordered inputs and winning arm of a bounded Heads::best call.
sidebar:
  order: 4
---

The optional `route_proof` example checks a single static selection. Supply your own expected
decision to the verifier, including the features, weights, ordered arms, two penalties and
winner. Anyone with the proof can read these inputs. Use only public data.

This is a research example. Scarb documents [limitations on proof soundness](https://github.com/software-mansion/scarb/blob/v2.18.0/website/docs/extensions/prove-and-verify.md).
Keep it out of admission, payment and serving paths. A valid example gives no evidence about
the origin of the features or weights, live load, confidence, placement or inference.

## Prepare a statement

Use a Unix host with Python 3.9+, the workspace Rust toolchain and Scarb 2.18.0. Put the
unmodified `scarb-verify` binary from that release on PATH. From the repository root, with
the default Cargo target directory, run

```sh
cargo build --locked -p hanzo-router --example route_proof
cd hanzo-router/examples/route_proof
python3 proof.py decision.json > args.json
```

The example calls the router's `Heads::best` with the supplied `Slo` penalties. It refuses to
produce arguments if the winner differs. The synthetic fixture selects `low-latency` (index 1).
Keep the expected JSON independent of the party supplying a proof.

## Verify an existing proof

For a proof from the same executable and statement, run

```sh
python3 proof.py decision.json --proof proof.json
python3 replay.py proof.json
```

The first command prints the selected arm, index, proof size and elapsed microseconds on
success. The second runs the bundled fixture and rejection cases. The wrapper checks the
public statement and pinned parameters before passing the same bytes to Stwo in a fresh
directory. Running `scarb verify` alone skips the comparison to your expected decision.

The local tool reads at most 16 KiB of input and 16 MiB of proof plus one overflow byte.
It limits the Stwo child to 15 seconds of wall time and CPU time, and 512 MiB of address
space on Linux. These limits do not sandbox the Python parser. Run untrusted data in a
separate resource-limited environment.

## Reproduce the proof

Start in the example directory after preparing the arguments. Proving is memory intensive.
A single CPU run used about 14.7 GB of peak memory footprint on macOS. A fresh run uses
execution ID 1. Substitute the ID printed by Scarb if you have run this program before.

```sh
cd cairo
scarb --offline build
scarb execute --target bootloader --no-build --output standard --arguments-file "$PWD/../args.json"
RAYON_NUM_THREADS=1 scarb prove --execution-id=1
scarb verify --execution-id=1
cd ..
proof=cairo/target/execute/route_proof/execution1/proof/proof.json
python3 proof.py decision.json --proof "$proof"
python3 replay.py "$proof"
python3 compare.py
```

The last command checks 48 additional decisions against an integer reference, the native
selector and Cairo execution, including ties and boundary values. It generates no proofs.

## What the proof binds

For schema `hanzo.router.pick/1`, each numeric input is a signed integer in
`[-16384, 16384]` divided by 256. Penalties are nonnegative. There are 16 features, 192
row-major weights and two to four arms with 12 profile entries each. The 12 entries
include latency at index 8 and cost at index 9. Ordered model names must be distinct,
nonempty UTF-8 strings of at most 64 bytes.

The public words start with the arm count and eight big-endian u32 words of SHA-256
over the schema bytes followed by each ordered name prefixed by its big-endian u32
byte length. Next come the cost and latency penalties, features, weights and arm
profiles. Each numeric numerator is biased by 16384. The Cairo return value includes
the schema tag, this entire word array and the first maximizing index.

For every arm, Cairo computes `x^T W p - lambda * cost - mu * latency` in units of
`1 / 256^3`. The two penalty products are scaled by 256. The sum of absolute terms is
at most `192 * 2^42 + 2 * 2^36 < 2^50`. All intermediate dyadic quantities fit exactly
in binary64. Both penalties also fit exactly in binary32. Cairo adds a common offset of
`2^50` before unsigned comparison, retaining the first arm on a tie.

The verifier pins the bootloader, executable hash, canonical preprocessed commitment
and proving parameters. A change to the executable or toolchain needs a fresh review
of these constants. Never derive them from an untrusted proof.
