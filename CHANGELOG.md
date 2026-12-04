# CHANGELOG

**Current release: v1.6.1 (2026-12-04)** - the release entry is the section
`## v1.6.1 (2026-12-04)` below, and the entry of v1.6.0 follows it. The entries
above them are the development journal of the sessions that produced them.

- Session twenty six: the obligation behind the selection, and the public
  trail that answers it.
  - The seed plan does ask for a maintained project, and the request is
    written down in three places that can be read.
  - The announcement itself carries six conditions of entry.  Condition 3 asks
    for at least one core maintainer who can sustain maintenance and
    iteration; condition 6 says that after selection the project must be
    **mirrored to GitLink**, for display, management and the settling of
    results.  That one is unconditional and it binds every release.
  - The rules of the fund that carries the money say what "maintained" means
    to the evaluator: the key project rules weigh the sustainable development
    capability and the openness of the project (article 7), ask a project
    running longer than six months to publish its state of implementation at
    least once every three months (article 8), and ask for a close-out report
    (article 10).  The special fund rules are harder still: a fund that has
    not worked to its plan is told to rectify and may have its public
    activity suspended or be terminated (article 12), missing the annual
    plan and budget suspends the public activity with three months to
    rectify (article 13), and a fund that has not run for a consecutive year
    is terminated (article 14).
  - **What the public trail of this project says today (2026-12-03), measured
    by `scripts/audit_public_maintenance.py`, which only reads:**  GitHub was
    last pushed on 2026-10-24 - forty days ago - with 83 commits, one tag
    (v1.5.0), **no release entry at all**, 1 star, 0 forks and 0 open issues;
    the GitLink mirror is present and in sync with the same commit 1b8b143,
    so condition 6 is satisfied; PyPI carries 1.4.0, 1.4.1 and 1.5.0, the
    last on 2026-10-24.  Meanwhile the working copy holds **99 commits ahead
    of the published baseline, 505 files and 333 828 added lines**, with the
    v1.6.0 candidate complete and validated.
  - **The conclusion is not comfortable.**  Both written conditions are met,
    but they are met on the public side, and the public side is what an
    evaluator opens.  What opens today is a repository with one release in
    eighty three commits, forty days of silence and an empty releases tab,
    while the evidence that would answer the evaluation sits in a branch that
    was never pushed.
  - So the version ladder is not a preference any more, it is a condition:
    v1.6.0 first, then the refresh of the routing table, then the count per
    call, then the int8 KV, with **at least one rung per quarter** and the
    GitLink mirror refreshed with each of them.
  - Nothing was published by this session.  The manifest still says
    `publish_allowed=false`; the tag, the push and the package remain the
    owner's decision.
  - The evidence is in the repository:  `docs/results/public_maintenance_audit_20261203.json`
    and `scripts/audit_public_maintenance.py`.
- Session twenty five: the byte axis, measured, and the launch floor.
  - The last number of section 4.29 was arithmetic:  eight bit weights would
    be 4.02 GB instead of 8.045 and would save about 2.7 ms of a step.  It is
    measured now, on the card, with the instrument of session 45, which
    reproduces it (6.172 ms against 6.167, and 6.575 against 6.575).
  - **Half the bytes is not half the time.**  The read of 4.022 GB in the
    same 145 calls takes 4.087 ms and not 3.3, and the difference between the
    two reads is the roofline of the card:  1613 GB/s, the read peak measured
    for the third time and from the other side.  What is left of the read
    when the bytes are taken away is 1.593 ms of fixed cost, 11.0 us for each
    of the 145 launches.  **A launch on this card is not free.**
  - **The eight bit product of this stack is slower than the bfloat16 one.**
    It refuses a single row and wants more than sixteen, so it was measured
    padded to seventeen, where the weight bytes do not change:  4.022 GB in
    7.452 ms, 540 GB/s, against 6.685 ms and 1203 GB/s for the bfloat16
    product at the same shape.  Half the bytes and a third of the rate is a
    slower product, and the byte axis is closed with the stack as it stands.
  - The reductions of narrow types on this backend run at 76 GB/s against
    1223 GB/s for bfloat16, so a W8A16 or W4A16 kernel would have to do its
    own loads and its own unpack:  a kernel of our own, not a configuration.
  - What the axis would be worth if that kernel existed:  1.36x for eight bit
    and 1.67x for four bit, and the number of section 4.29 was right to two
    per cent.
  - The elementwise line of the step, decomposed at last:  252 small kernels
    in a step, 1.139 ms, 12.2 per cent of a token, moving about five
    megabytes:  an effective rate of a few GB/s, three orders of magnitude
    below the roofline.  It is nothing but the price of 252 launches, it is
    the same in the vendor arm, and it is the largest single item left on the
    card - 10.5 per cent of a token if it were fused - in somebody else's
    model layer.
  - The evidence is in the repository:  `docs/results/gemv_bytes_session47.json`
    and `scripts/map_weight_gemv_bytes.py`.
- Session twenty four: the price of the eager path, again, and the correction
  of 4.28.
  - The two defects are fixed and the fix is measured.  The eager path at 52
    counts went from 41.410 to 48.437 tok/s and at 104 counts from 43.471 to
    48.678 tok/s, so the price of the eager path against the captured graph
    fell from -62.27 to -55.57 per cent and from -59.91 to -55.13 per cent.
    The graph arm did not move (-0.68 and +0.06 per cent), which is the
    control:  the fix touched the eager path and nothing else.
  - The attribution of 4.28 is wrong by a factor of ten.  The two arms differ
    in more than the attention:  `scripts/validate_graph_worker.py` sets
    `enforce_eager=not args.graphs`, so the graph arm captures a CUDA graph of
    the whole model and the eager arm launches every operator of the model on
    its own.  The synchronisation was 6.7 of the 62.3 points;  the other nine
    tenths is the launch path of the runtime, which no count can buy back.
    **The count that follows the call is worth the 1.6 to 2.5 points of
    section 4.25, not sixty.**
  - The kernel already does the half that is hard:  the decode kernel reads
    the length of the sequence from device memory on every call
    (`seqlens[bid]`), so the length of the KV cache already follows the call
    inside a captured graph.  The count is a parameter of the launch
    (`dim3 grid(B, Hkv, num_splits)`) and a captured graph bakes it, so the
    count can be moved the same way:  a scalar in device memory, the grid at
    the ceiling of the table, and the CTAs beyond the count of the call
    leaving before they read anything.  A new shared object in the v20
    family;  the frozen sources are not touched.
  - The evidence is in the repository:  `docs/results/session46_*.json` (the
    eight arms) and `docs/results/session46.log` (the guard and the summary).
- Session twenty three: the weight GEMV, the half of the step that nobody
  measured.
  - The traffic is fixed by the model:  Qwen3-4B in bfloat16 reads 8.045 GB
    of weights per decode step, 4.022 G parameters, 100.9 M of them per layer
    across the thirty six layers and 389 M of the head.  At the 1611 GB/s read
    peak of the C500 that is 4.99 ms of a step, which is the roofline of the
    weight GEMV.
  - The trace of the running server says what is actually paid:  the weight
    GEMV calls come in a cycle of exactly 145 calls, and the cycle repeats
    exactly sixty three times in the window of the trace - one head and four
    projections for each of the thirty six layers.  That is 5.715 ms of a
    step, 8.045 GB, 1408 GB/s, which is 87.4 per cent of the read peak.  The
    whole step is 9.33 ms of wall clock, 107 tok/s with the profiler on,
    against the 111 tok/s of the end to end run of the campaign:  the trace is
    the same engine.
  - The matrix to shape map is exact, because the order inside a step is
    fixed by the model:  the fused qkv at 1305 GB/s, o_proj at 1136, the fused
    gate and up at 1484, down_proj at 1389, and the head at 1636 GB/s, which
    is above the read peak of the campaign.  1611 GB/s is a probe and not a
    wall.  The two small projections are the only gap left on this line:
    260 us of a step, 2.8 per cent of a token, if they ran at the rate of the
    big ones.
  - The first micro benchmark of the weights said 14.541 ms per step, and it
    was wrong twice:  the instrument paid a window of 30 us for each of the
    253 matrices of a step, which is 6.9 ms of pure instrument, and the model
    of the step did not fuse the projections.  Measured the way the model
    runs it, one graph of 145 calls is 6.167 ms and the unfused structure of
    253 calls is 7.659 ms.  The 14.541 ms is 6.167 ms of work, 1.492 ms of
    the price of not fusing and 6.882 ms of the price of the instrument.
  - The control settles the headroom:  a pure read of the same 8.045 GB, as
    145 reductions in the same structure, takes 6.575 ms, and the GEMV is
    0.408 ms faster than the read that moves the same bytes in the same
    structure.  There is nothing left inside the weight GEMV at bfloat16.
  - The ceiling of the decode is therefore measured on both of its axes:  the
    attention at 1433 GB/s, 88.9 per cent of the read peak, and the weights at
    1408 GB/s, 87.4 per cent.  The last per cent of this campaign is not in a
    kernel, it is in the number of bytes:  the weights at eight bits would
    take 2.7 ms off a step, the KV cache at eight bits is the other axis and
    the same trade, and the batch amortises the weights over the tokens, so
    the question of the weights is a question of the single request regime
    only.
  - The measurement is in the repository:  `scripts/map_weight_gemv.py` (the
    micro benchmark that was wrong), `scripts/map_weight_gemv_step.py` (the
    step as the model runs it, with the control of the same bytes and the
    cost of the window), `scripts/analyze_gemv_cycle.py` and
    `scripts/analyze_gemv_matrices.py` (the trace).  The seven evidence
    files are in `docs/results/` under the name `gemv_`.
- Session twenty two: the rule that makes the service safe, and the recipe
  that makes the build.
  - The fault of the batch axis was pinned to three conditions at once:  a
    split count above one, rows of the block table that are longer than the
    sequence needs, and page ids in the tail of those rows that no pool
    holds.  The build of the champion faults the same way, so the fault is in
    the decode kernel and not in the swizzle.
  - The fix is one rule:  the page id of a tile may be read exactly when the
    tile has a key inside the sequence, because a page belongs to a sequence
    when its first key is inside it.  The check costs one comparison and no
    value that the decode does not already hold:  no division, no running
    time bound of its own, no new dependency.  The v21 decode is the champion
    with that rule, the v16 source stays frozen, and the v21 source is
    written out of it by `csrc_native/make_v21_source.py`, in forty one lines.
  - The probe of the fault passes on the bounded decode:  the variants that
    faulted fault no more, and the numbers of the wide rows of a service are
    the numbers of the tight rows of the bench, bit for bit, at a batch of
    eight with ragged and with uniform lengths and at a batch of sixteen and
    of thirty two with ragged lengths, while the champion faults on the same
    tensors.
  - The rule is free:  in the sweep of forty shapes with the recipe of the
    champion on every arm, the v20 build is at worst 2.08 per cent slower
    than the champion, the v21 build 2.79 per cent and the v22 build 1.57 per
    cent, and the largest error against the vendor is 3.05e-05, the same as
    the champion's.
  - The gate that called the rule expensive was measuring the wrong thing.
    The recipe of the champion carries `-DMXFA_WARP_BARRIER=1` and the build
    script of the champion does not carry it, so every rebuild of the
    champion from the script is seventeen per cent slower than the champion
    itself, with the source of the champion or with the source of the rule.
    The recipe of session twenty nine rebuilds the artifact of the campaign
    byte for byte, sha256 `06fb67d410d912e5446940de6767cd4bb91d317e69d3a0e4e89f55da3ad231ed`.
  - The instrument has a rule of its own:  the state of the card drifts
    between the sweeps.  The same artifact measured 0.0724 ms and 0.0850 ms
    five minutes apart, and four sweeps of the same file back to back
    measured six tenths of a per cent apart.  A comparison across two sweeps
    is not a comparison, so the tables of the campaign, which are built from
    one sweep each, are the ones that hold, and the end to end numbers of
    two sessions are not comparable with each other.
  - The end to end batch axis was measured again with the fix, in one session:
    the single request tier gives +9.47 per cent against the vendor, and the
    swizzled build that carries no bound gives 111.088 tokens per second
    against the 111.208 of the v21 build, so the rule costs +0.11 per cent
    end to end.  The tiers of eight, sixteen and thirty two requests finish
    now, and they give -1.24, +0.17 and +0.44 per cent:  the two halves of
    the gain cancel in a batch, which is what the account of section 4.26
    said before the fix was in.  The guard of the session passed:  the vendor
    arm never reached the tensor core decode, every arm that names it did,
    and the tokens of every arm are the tokens of the vendor.
  - The price of the graph was measured, and it is sixty per cent of the
    tokens and not the two points that the idle share of the device
    predicted.  The eager path reads the length of the KV from the device
    once per layer per token with `cache_seqlens.max().item()`, and a device
    to host copy is a synchronisation:  the host waits for the device to
    drain, the pipeline of the thirty six layers is broken, and the time of
    a token becomes the sum of the layers instead of their maximum.  The
    captured graph never reads the device, because its count comes from the
    host side table.  At 52 counts the graph gives 109.765 tok/s against the
    41.410 of the eager path, and at 104 counts 108.428 against 43.471.
  - The first run of that experiment was wrong in a way that is worth more
    than the price:  the graph arm ran in the mode that forces the
    tensor-core backend, and in that mode the capture asks the routing table
    for the count, and the table refuses a graph whose extent is past the
    range the table was proven over - which is every graph of a service,
    because the extent of a graph is the width of the block table and the
    width of the block table is the pool.  The refusal left the capture with
    a count of one, and a decode without the parallelism of the splits is an
    order of magnitude slower than the vendor:  10.1 tok/s against 101.  The
    guard caught it, because the arm did not run the count it names.
- Session twenty one: the concurrency axis of the end to end decode, and the
  fault that it found in our own kernel.
  - The end to end run of the batch axis ran four tiers: one request, eight,
    sixteen and thirty two, each with its own context and its own prompt per
    request.  The single request measured 101.476 tokens per second for the
    vendor and 111.077 for the arm of this campaign, which is +9.46 per cent,
    and that agrees with the +8.30 per cent of the count axis.
  - The tiers of eight, sixteen and thirty two requests did not finish: the arm
    of the tensor core decode returned an illegal memory access in the decode
    kernel, in the first pass of the replay of the graph, while the vendor arm
    of the same tier did finish.
  - The fault was bisected at the operator level with a probe that calls the
    same kernel with the same numbers and changes one argument at a time.  It
    needs three things at once: a split count above one, rows of the block
    table that are longer than the sequence needs, and page ids in the tail of
    those rows that no pool holds.  The build of the champion faults the same
    way, so the fault is in the decode kernel and not in the swizzle.
  - The bisection also says why the operator bench never met it: the bench
    builds rows of the block table that are exactly as long as the sequence
    needs, so the tail of a row is never read, while the service hands the
    kernel rows that are as long as the pool allows.
  - The prediction of the trace model of the batch axis, which said that the
    gain would grow to 10.6 per cent at a batch of eight, was wrong: the
    account of the operator level says that the copy that the batch saves and
    the attention that the batch loses are of the same size, and the net is
    negative.
  - The two tables of the campaign stay as they are, because the fault is not
    measured away yet, and the batch axis of the campaign has no end to end
    number.
## Ceiling session eighteen: the end to end run of the four arms

The campaign now has an end to end number that is not a projection.  Four arms
of a balanced A/B - every arm in every position exactly once, four repeats -
over a served request of 8128 prompt tokens and 64 generated ones, on the
Qwen3-4B model, with the tokens of every arm checked against the vendor:

| arm | the table it names | median tok/s | against the vendor |
| --- | --- | --- | --- |
| vendor | none | 101.473 | - |
| s88v17 | the champion build at 88 counts | 108.729 | +7.15 % |
| **swz52** | **the swizzled build at 52 counts** | **109.586** | **+8.00 %** |
| swz104 | the swizzled build at 104 counts | 108.688 | +7.11 % |

The table of the swizzled build at 52 counts is the table of the campaign.  It
is 0.79 % faster than the table of the long context, and the spread of the arms
is 0.4 % to 1.1 %, so the difference is outside the noise.

**The count that the operator wants is not the count that the served request
wants.**  The operator sweep puts the swizzled build at 8192 tokens and four
query heads per key head fastest at 104 counts (0.0701 ms, against 0.0712 ms
at 88 and 0.0717 ms at 52), and the end to end run puts the same build at 52
counts first.  The merge of the splits reads the partials of every split and is
paid once per layer, so in a request of thirty six layers a count of 104 asks
for twice the partials of a count of 52 and pays for it thirty six times,
while the decode saving of the higher count is paid once.  A table with the
better worst case (the swizzled build at 104 counts, +15.42 %) is the worse
table end to end: the worst case is a property of the class and the served
request is a property of the request.

Evidence: `docs/results/e2e_ab_session33.json`.

**The explanation of the count in this entry was wrong.**  The merge
of the splits is 0.0927 us per count for the thirty six layers of one token
and not for one layer, so it is 0.06 per cent of the time of a token and it
cannot pay for a difference of the size that was observed; what decides the
count is the parallelism of the splits, and the slope of that parallelism
changes sign at 6144 tokens.  The ceiling session twenty rewrites the law
and measures the count axis end to end.
## Ceiling session nineteen: the first run of a session, and what a table is

Two corrections to the reading of the four arm run, and the instrument that
the count axis will use.

**The first run of a session is not a measurement.**  The vendor of the four
arm run sat in the first position of the first round and measured 100.395
tok/s against a median of 101.600 over its three later rounds: the first run
of a session pays 1.19 % for the clocks of the machine.  The other three arms
of that round were in the second, third and fourth position and all of them
stayed inside their own spread, so the cost is paid once, by the run that
opens the session, and the baseline paid it alone.  The gain of the table of
52 counts is therefore **+7.86 %** against the median of the three warm runs
of the vendor and **+7.93 %** against their mean, and the **+8.00 %** that
the entry above quotes is the one against the median of the four runs of the
vendor, which holds the cold run inside it.  The run itself is sound - the
order was rotated and every arm sat in every position exactly once - it is
the reading that has to carry the correction.  The count axis opens with a
warm up run that is thrown away.

**A routing table is four numbers and a fingerprint.**  At runtime the
adapter reads the route, the count, the build and the two ends of the KV
range of a class, and it refuses a build whose fingerprint does not match the
file on the disk.  The improvement numbers, the improvement by KV length, the
request profiles and the gating block are not read at all.  The copies of the
count axis therefore carry no improvement number of the base count, they are
measurement tables and they are marked as such.  And an arm that was quietly
replaced by the vendor cannot be seen in its throughput: it is only visible
in the dispatch log, so the guard of the count axis reads the count that the
runtime really used, and the token by token match with the vendor, out of
every run of every arm.

The count axis itself is ready: nine arms - the vendor, the table of the
long context at 88 counts, and the swizzled build at 32, 40, 48, 52, 64, 80
and 104 counts - six rounds in a rotated order, a warm up run that is thrown
away, and a guard that has to pass before any of the numbers is read.  The
script was run on this side against the tables of the repository, and it
bakes the seven tables, checks the fingerprint of the build, routes every
baked table through the adapter of the repository and refuses the results
that are not the arm they name.

## Ceiling session twenty: the count that a request wants, and the coverage of the table

The count of a routing table was measured end to end for the first time, and
the coverage of the table turned out to be a choice rather than a limit.

**The count axis.**  Nine arms - the vendor, the table of the long context at
88 counts, and the swizzled build at 32, 40, 48, 52, 64, 80 and 104 counts,
each one baked into its own table - six rounds in a rotated order, a warm up
run that is thrown away, and a guard that has to pass before any number is
read.  The guard exists because an arm whose build does not match the
fingerprint of its table is not an error: the runtime falls back to the
vendor, the arm measures the vendor, and the comparison looks like a
result.  The guard reads the count that the runtime really used out of the
dispatch log of every run of every arm, and it checks the token by token
match with the vendor.

The table of 52 counts came out at 109.100 tok/s against 100.738 of the
vendor, which is +8.30 per cent, and 48, 52 and 104 counts are one number:
the difference between 52 and 104 is -0.20 per cent against a spread of
1.01 per cent.  The count that is too small is the one that shows: 32 counts
is 4.46 per cent behind 52 counts, which is 25 per cent at the operator level.

**The law behind the numbers, and the law that was wrong.**  The campaign had
built a model of the count on the merge - 0.0927 us per count, from the trace
of session 24 - and that model says that more counts are always worse.  The
merge is 0.06 per cent of the time of a token and cannot pay for a difference
of the size of the one that is observed.  What decides the count is the
parallelism of the splits, and its slope changes sign: below 6144 tokens a
split has too little work to pay for itself, above it the decode of a long
context is exactly what the splits buy, and the slope keeps turning negative.
The count that a request wants is the count that buys enough parallelism to
cover the KV cache, and it grows with the context.  The law was rewritten
after the sweep of section 4.18 was read properly, and the old one is kept
here as the negative record it is.

**The coverage of the table was a choice.**  The table of the campaign was
built with `--max-kv-len 12288`, and the sweep before it had measured the
swizzled build at 16384, 24576 and 32768 tokens as well: it is still ten
per cent ahead of the vendor at the top of the context window of the model.
The runtime refuses a graph whose extent is past the upper end of the range
that its table was proven over, so a deployment that serves a context above
12288 tokens is served by the vendor and gets nothing out of this work.  The
table with the long coverage covers 512 to 32768, the whole context window
of the model.

**The vendor has no cliff, and the reason is worth writing down.**  The
vendor recomputes the count of the splits at every launch, so a short request
gets the count it wants.  This campaign bakes its count into a CUDA graph,
and that is the whole of the compromise of the table.  The eager path of the
runtime bakes nothing, so it has the property of the vendor, and the price
of that property - the launch overhead that the graph was there to remove -
is the one number of the next ceiling that has never been measured.

## v1.6.1 (2026-12-04) - the routing table that carries its own measurements

The routing table of v1.6.0 routed two shape classes to a binary whose worst
case had never been measured.  The split count of the first class was forced
for the count axis of the end to end sweep, and the numbers of the base table,
which describe another build, were removed; the second class carried the
numbers of that base table.

This release ships the table that was measured instead of the table that was
inherited.  It was measured on a second C500 instance, with the binary the
deployment installs, under a manifest that names the shape classes, the KV
lengths, the split counts, the rounds, the seed, the candidate identity and the
gates before any timing run.

### Release highlights

- **Both classes of the shipped table now carry measured numbers.**  Batch one,
  GQA four: worst case **+20.61%**, lifetime **+21.98%** over the whole
  served request.  Batch one, GQA eight: worst case **+12.26%**, lifetime
  **+14.20%**.  The table of v1.6.0 carried no number at all for the first
  class.
- **The split count moved from 52 to 48.**  The sweep carried 8, 16, 32, 48,
  52, 64 and 104, and 48 is the count that maximises the worst case over the
  KV range of each class.
- **The coverage of the GQA eight class reaches 128 tokens.**  The table of
  v1.6.0 served that class from 512 tokens upwards, because the base table
  measured it 4.73 per cent slower at 128.  With the deployed binary it is
  11.40 per cent faster there, so the class covers 128 to 12288 tokens, like
  the GQA four class.
- **The end to end result does not move, and that is the point.**  On the
  second instance, against the same vendor arm and with the arms rotated, the
  table of v1.6.0 gives **+10.14%** and the refreshed table **+9.88%**; the
  0.26 point difference is inside the run to run spread, the vendor arm itself
  spanning 1.6 points.  The first instance measured **+9.47%** for v1.6.0.
  The result replicates on a second card; what the refresh changes is what the
  table knows about itself.
- **The short context is measured end to end as well.**  At a 128 token
  prompt the refreshed table serves the request on the in-house path
  (**+%.2f%%** against the vendor, where the table of v1.6.0 measured
  **+%.2f%%**), and the dispatch record shows the class match.
- **The binary is the same one.**  The second instance rebuilds the champion
  of v1.6.0 byte for byte, so the digest this table pins is the digest v1.6.0
  pinned, and a deployment of that build keeps working without a new pin.
- **The development dependency gap of v1.6.0 is closed.**  Two test modules of
  the v1.6.0 line import numpy at module scope and the CI workflow did not
  install it, so the first run of that line on GitHub stopped during the
  collection.  numpy is in the development extra now, and the CI of this
  release is green on Python 3.10, 3.11 and 3.12.

### Measured results

- **140 split configurations over 20 logical shapes were swept.**  109
  cleared the gates of five per cent and 1e-3, 31 were below the improvement
  gate, and none failed the error gate or produced a non finite output.
  ([sweep](docs/results/mma_sweep_v1_6_1.json),
  [audit](docs/results/mma_sweep_audit_v1_6_1.json),
  [frozen plan](benchmarks/configs/v1_6_1_refresh.json))
- **The shipped table is**
  [`graph_profile_v1_6_1.json`](docs/results/graph_profile_v1_6_1.json).
- **The end to end comparison is**
  [`e2e_b1_8128.json`](docs/results/e2e_b1_8128.json) and
  [`e2e_b1_128.json`](docs/results/e2e_b1_128.json): three arms rotated, one
  request, 8128 and 128 token prompts, Qwen3-4B, vLLM 0.17.0.

### Not established

- The refresh does not extend the table beyond batch one.  At a batch of two
  and above the operator is slower than the vendor, and the gate hands those
  requests back, exactly as in v1.6.0.
- The table covers no context beyond 12288 tokens, no GQA 7, no prefill and no
  CUDA Graph capture.
- The numbers are the numbers of one card and one stack.  Two instances of
  the same die were measured, which is a replication of the end to end result
  and not of every operator level number.

## v1.6.0 (2026-12-03) - auditable shape-level measurement and scheduling

v1.6.0 is published: the tag `v1.6.0` on GitHub and on the GitLink mirror,
and the `mxflashattn==1.6.0` distribution on PyPI. This entry records the work
that is complete, the experiments that were rejected by measurement, and the
single decision experiment that still requires a C500.

Baseline: v1.5.0 (`1b8b143`).

### Release highlights

- **Bound every performance profile to the candidate binary.** A calibrated
  profile now records the SHA-256 of the shared object it was measured against.
  When the runtime binary does not match that digest, the profile is rejected
  instead of being applied to a different build.
- **Added a resumable, auditable sweep pipeline.** A frozen manifest declares
  the shape matrix, split configurations, warmup, rounds, seed, candidate
  identity and acceptance gates before any timing runs. The sweep writes one
  result per logical shape so an interrupted instance can resume, and an
  independent audit step rejects duplicate shapes, duplicate split
  configurations, missing configurations, configurations outside the declared
  matrix, inconsistent metadata and non-finite outputs.
- **Added a three-way operator comparison.** Candidate, project v1.5 M1 and
  MetaX vendor are timed in the same process with randomized interleaving and
  identical inputs, warmup policy and round count. Every timed arm keeps its
  raw CUDA-event samples.
- **Fixed a shared-memory overrun.** The W4 cross-warp reduction path requires
  33,280 bytes of scratch, but one experimental launch allocated only 32,768
  bytes and wrote 512 bytes past the end of the allocation, raising an illegal
  address error. The launch allocation is now
  `max(staging_smem, reduction_smem)`. The "2 active CTA" occupancy reading
  produced by the undersized allocation was invalid and is not cited anywhere.
- **Fixed duplicated vLLM dispatch evidence.** Some fallback and dispatch
  events were recorded twice for a single call. The duplicate worker event was
  removed and re-verified on a real vLLM 0.17 request.
- **Expanded the Qwen3-4B operator profile from one measured batch shape to
  four**, and re-verified the exact-profile dispatch and the safe fallback to
  vendor on a real worker.
- **The C500 decode path is a routing table and not an exact shape.** A class
  of shapes is routed to the tensor-core backend only when it wins at every
  swept KV length of the class, and the table publishes the KV range it was
  proven over.  A capture whose extent is past that range is refused and the
  request goes to the vendor; the table of the campaign covers 12288 tokens.
- **One rule makes the service safe.** A page belongs to a sequence when its
  first key is inside it:  one comparison, no division, no runtime bound of
  its own.  It removes the fault that the batch axis found - a split count
  above one, rows of the block table wider than the sequence needs, and page
  ids in the tail of those rows that no pool holds - and it costs nothing
  measurable.
- **The end to end result.** The in-house path is **+9.47 %** on a real
  request at a batch of one, on an 8128-token prompt that generated 64
  tokens (111.208 against 101.587 tok/s), and at a batch of 8, 16 and 32 it
  is within 1.3 % of the vendor:  the campaign's number is the number of a
  single request, and the path does not multiply with the batch.  The 12288
  tokens are the coverage of the routing table, not the context of that
  measurement.
- **The ceiling of a decode step is measured on both of its axes.** The
  attention is at **1433 GB/s** against the **1611 GB/s** read peak of the
  card, and the weight GEMV is at **1408 GB/s** for the 8.045 GB a step
  reads, which is faster than a pure read of the same bytes in the same
  structure.  **At bfloat16 there is no kernel-level room left on either
  line**, and the last per cent is in the number of bytes.
- **The eager path stopped synchronising with the device.** It used to read
  the length of the KV from the device once per layer per token, and a
  device to host copy makes the host wait for the device to drain, so the
  pipeline of the thirty six layers was broken and the time of a token
  became the sum of the layers.  The length comes from the metadata of vLLM
  now, and the state of the batch is read once per step.
- **A refusal of the table goes to the vendor.** A forced capture whose
  count the table refuses used to fall back to a decode with one split, which
  is an order of magnitude slower than the vendor it was supposed to beat
  (10.1 tok/s against 101).

### Release materials

- **The routing table of the release is named and shipped.**
  `docs/results/graph_profile_v1_6_0.json` is a byte-identical copy of the
  campaign table `graph_profile_session41_single_v21.json`: two shape classes
  at batch one, a split count of 52, the build `v21`, and KV ranges that
  reach 12288 tokens.  It is the single-workload table of session 41; the
  140-shape dispatch profile of the campaign is a separate artifact and is not
  the table this release deploys.
- **A deployment declares the binary it deploys.**  The table carries the
  SHA-256 of the shared object that was measured, and a rebuilt one hashes
  differently, so `scripts/pin_build_fingerprint.py --force` writes the hash
  of the deployed artifact into the table and prints both hashes.  Without
  that step the runtime refuses the class and the vendor serves the request,
  which is the designed behaviour and not a failure.
- **The headline claim was corrected to the measurement.**  The +9.47 % was
  measured on an 8128-token prompt that generated 64 tokens; the 12288
  tokens are the coverage of the routing table.  The earlier wording mixed
  the two, and every public document of this release now states them
  apart.

### Measured results

- The self written tensor-core decode kernel wins **136 of the 140 shapes** of
  the dispatch sweep against the MetaX vendor, with a **median improvement of
  19.27 %**, a mean of 21.40 % and a best case of 50.59 %.  The four losses are
  between -0.06 % and -2.45 %.  **124 shapes** clear the 5 % routing gate and
  those are exactly the shapes the dispatch profile routes to the MMA backend;
  no shape fails the error gate and no output is non finite
  (`docs/results/head_to_head_v6.json`, produced by
  `scripts/summarize_head_to_head.py` from the same interleaved sweep that
  the profile is built from).
- Broken down, every shape at head_dim 64 is won (70 of 70, median +24.86 %,
  worst +7.73 %) and every shape at gq = 4 is won (70 of 70, median +20.55 %).
  The four losses are all at head_dim 128, gq = 8, a batch of 8 or more and a
  KV of 2048 keys or more, where the vendor's split-KV path is already at the
  bandwidth limit.
- The frozen W4 tensor-core candidate is correct across the whole 70 logical
  shape matrix, with a maximum absolute difference versus vendor of
  `2.44140625e-4`.
- Two independent sweeps intersect on **17 configurations covering 9 of 70
  logical shapes** at the `>=5%` latency-reduction and `<=1e-3` error gates.
  The strongest rechecked point reduced operator latency by **20.39%** versus
  vendor.
- For comparison, the v1.5 default M1 path met the 5% gate on **0 of 70**
  shapes and its best point was 0.97%.
- Single-buffer staging was faster in **100 of 100** same-configuration
  comparisons, median 10.64%. Taking the best measured split for each logical
  shape, it was faster for 25 of 25 shapes, median difference 27.68%.
- Replacing the hand-written float-to-half conversion with the SDK's
  `__float2half_rn` was faster in **64 of 64** comparisons for NWARP=3 and
  64 of 64 for NWARP=6, median 10.75% and 9.37%.
- A warp-level staging barrier helped the longer KV cases: for KV 2048 and
  8192 it was faster in 32 of 32 comparisons, median 4.98% for NWARP=3 and
  11.31% for NWARP=6. It is not a universal improvement.
- Four exact Qwen3-4B operator shapes (`batch` 1/2/4/8, KV 128, GQA 4,
  `kv_heads` 8, head dimension 128, page size 16, split 1) completed a
  500-round independent recheck with latency reductions of 5.57% to 9.69%,
  median 7.16%, and a maximum absolute difference versus vendor of `2.44e-4`.
- A real vLLM 0.17.0 Qwen3-4B request recorded 108 attention events: 36
  `vendor_prefill_or_blocked`, 36 `mma_split_decode` on the exact `KV=128`
  profile, and 36 `vendor_direct` for the next unprofiled shape. The run status
  was `mma_profile_dispatch_verified`. This verifies exact-profile dispatch
  and safe fallback in a real worker; it is not an end-to-end speedup.

### Technical ceiling probe (2026-11-27)

A single C500 session measured the ceiling of the current in-house MMA Split-KV
kernel family across five variants (`w2`, `w3`, `w4` at `head_dim=128`; `w3`,
`w4` at `head_dim=64`), 70 logical shapes each, six split configurations per
shape, 350 cases, zero failures.

- The **ORACLE** ceiling, taking the best variant and the best split for each
  shape, is **54 of 140 shapes (38.6%)** against the Phase 0 single-variant
  baseline of 9/70.
- The reachable region is **`head_dim=64` (37/70, 52.9%)**, not
  `head_dim=128` (17/70, 24.3%). The arithmetic intensity of the attention is
  halved at `head_dim=64` while the KV bytes read stay the same.
- The crossover boundary is ordered by **KV length first** (KV 128: 89.3%,
  KV 8192: 7.1%) and **batch second** (batch 1: 80.0%, batch 64: 10.0%).
  GQA grouping is nearly irrelevant: GQ 4 and GQ 8 both pass 27/70.
- The best split count tracks KV length, and **over-splitting beyond the page
  count is slower in 70 of 70 shapes**, by 1.22x to 4.61x. Only three shapes
  need `split >= 16`, and `split = 32` adds nothing over `split = 16`.
- The ORACLE median ratio is 1.2199, so **more than half of the reachable shape
  space is still slower than vendor** even with hindsight selection.
- **`mxcc` is byte-level reproducible on this stack.** Rebuilding W4 and W3 on
  the instance produced digests identical to the frozen ones
  (`09434a00...41c47fa` and `6af2d6fb...395b736`). The earlier mismatch
  between the Phase 1 build-path label and the recorded source commit was a
  label inconsistency, not a reproducibility failure. **Release gate 6 is
  closed by this evidence.**
- The environment reproduces the Phase 0 optimum bit-for-bit: a Phase 0
  configuration self-test returned `best_ratio = 0.7990314978141826`, exactly
  the value Phase 0 recorded.
- Maximum absolute error versus vendor is `2.441406e-04` across all five
  variants, two orders of magnitude below the `1e-3` gate.

The `head_dim=64` region rests on a single sweep and has not been independently
rechecked. Nothing was changed in the runtime, and no shape entered dispatch.

Full report: [`V1_6_CEILING_PROBE_20261126.md`](docs/V1_6_CEILING_PROBE_20261126.md).

### Technical ceiling, second and fourth session (2026-11-27)

Two further C500 sessions measured the same 70-shape grid with two new kernel
families and re-measured the ceiling over 12180 measurements in total (0
failures, 0 non-finite results, maximum absolute error `2.441406e-04`).

- **v2b — 16-byte staging load.** The frozen kernel staged a KV tile with
  8-byte loads; with 16-byte loads the same row needs half the threads and
  half the memory instructions (32 -> 8 per tile per thread at D=128).
- **v4 — register-level software pipeline.** The loads of the *next* tile are
  issued before the MMA of the current tile and published into the shared
  buffer afterwards. The staging footprint stays at the single-buffer size,
  because C500 offers 64 KiB of shared memory per AP and a double buffer was
  measured at 0.507x / 0.684x.
- **v4 with the scalar page table — implemented, measured, rejected.** Keeping
  the page ids of a tile in two scalar registers removes the per-element
  integer division and the dependent block-table load, but it keeps six
  page-id scalars alive across the pipeline. `mxcc -resource-usage` shows the
  cost: 6 extra vector registers, and the occupancy estimate of the head_dim
  128 decode kernel drops from 7 to 6 warps per processing element. It is
  5.9% slower on head_dim 128 and 13.4% slower on head_dim 64, measured in
  one session by two independent methods (cross-process and same-process) and
  confirmed by the full ceiling sweep. The switch is off by default and the
  negative result is kept in the source.

| kernel family | ORACLE ceiling | hd128 | hd64 | dispatch criterion |
| --- | --- | --- | --- | --- |
| frozen v1 family (first session) | 54/140 = 38.6% | 17/70 | 37/70 | 51/140 = 36.4% |
| v2b (16-byte staging) | 69/140 = 49.3% | 23/70 | 46/70 | 65/140 = 46.4% |
| v4 family (page table on and off) | **81/140 = 57.9%** | 28/70 | 53/70 | **72/140 = 51.4%** |
| union of everything that was built | **81/140 = 57.9%** | 28/70 | 53/70 | **72/140 = 51.4%** |

- The champion is **1.458x (head_dim 128)** and **1.592x (head_dim 64)** faster
  than the frozen W3 reference on the 16 memory-bound shapes, at 48.7% and
  59.5% of the 1.6 TB/s HBM roof. The gap to the MetaX vendor reference is
  1.66x and 1.23x, down from 2.45x and 1.97x for the frozen kernel. The v4
  family was measured twice from the same source in two sessions and the
  factors reproduce to within 0.1%.
- **The v4 family subsumes the older ones**: adding the frozen v1 family and
  the v2b family to it adds no shape under either criterion. Two builds
  (`v4_n6_sp0` for head_dim 128, `v4_n2_sp0` for head_dim 64) cover 76 of the
  81 eligible shapes, i.e. 94% of the reachable ceiling with one kernel per
  head dimension.
- The dispatch profile is built **out of the ceiling sweeps themselves**, not
  from a separate heuristic: 29 sweeps give 140 vendor points and 72 dispatch
  points (head_dim 128 24/70, head_dim 64 48/70), with a geometric mean of
  1.460x against vendor on the dispatched shapes and 10 distinct winning
  builds. The profile compares absolute latency against the **median** vendor
  latency over all sweeps, which is stricter than the per-sweep ratio the
  ORACLE uses and drops 9 shapes whose win depended on a slow vendor sample.
- `scripts/verify_dispatch_profile.py` replays a profile through
  `AdaptiveDispatchPolicy` and asserts that the policy reproduces the profile
  on every measured shape, that the uncovered and unmeasured shapes stay on
  the vendor backend, and that the shipped defaults are fail-closed.

Full report: [`V1_6_CEILING_V4_20261127.md`](docs/V1_6_CEILING_V4_20261127.md).

### Ceiling session three (2026-11-27): the CTA barrier, and three routes closed by measurement

The ceiling was re-calibrated against the vendor's real decode kernel, and the
self written champion was pushed further. The vendor's decode path was
identified correctly this time: `flash_attn_with_kvcache` reaches MetaX's own
FA2 port, and the instantiated template is
`run_flash_splitkv_fwd_template<128, 16, 16, 1, true, true, mctlass::half_t, 128>`
(head_dim 128, block_m 16, block_n 16, one wave), not the `mcflashinfer` decode
kernel. The earlier derivation of the vendor geometry from
`mcflashinfer/attention/decode.cuh` is withdrawn.

| Measurement | Result |
| --- | --- |
| Hardware read peak (`torch.sum`, 2 GiB) | 1611.4 GB/s |
| Vendor FA2, same shape, split 0 / split 8 | 1369.7 / 1372.2 GB/s |
| Self v4 champion, before this session | 665.0 GB/s (split 2) |
| **Self v4 champion, after this session** | **798.1 GB/s** (split 2), `max_abs_err <= 3.05e-05` |
| Gap to the vendor | 2.06x -> **1.72x** |

The gain is one build flag. Every warp of a CTA owns its own key tile and its
own staging buffer, so the tile loop never needed the CTA-wide
`__syncthreads()`; replacing it with `__syncwarp()` (NWARP = 3) measured
665.0 -> 798.1 GB/s on b64 / s8192 / gq8 / hd128. The double buffer and the
scalar page ids changed nothing (798.6 and 797.8), and NWARP = 1 and 2 are
clearly worse (630.9 and 630.4).

The full record, including the three routes this session closed by measurement
and the 8-byte bulk-copy probe, is in
`docs/C500_V7_STAGING_AND_SWIZZLE_20261127.md`.

### Ceiling session four (2026-11-27): the time budget, the access-pattern ceiling, and the vendor's real geometry

This session changed the diagnosis rather than the number. Three assumptions that
had been carried since v1.5 were measured and dropped, and the self-written
champion moved from 798 to **857 GB/s**.

**The kernel is not compute bound.** A time-budget ablation on the same shape
(b64 / s8192 / gq8 / hd128 / page16, split 2) removed pieces of the decode
kernel one at a time:

| Variant | Median | GB/s | Share of the kernel |
| --- | --- | --- | --- |
| Vendor FA2 | 1.568 ms | 1369.3 | reference |
| Self v4, complete | 2.693 ms | 797.5 | 100 % |
| Self v4 without the eight QK MMAs | 2.352 ms | 913.0 | QK is worth 14.5 % |
| Self v4 without the eight PV MMAs | 2.421 ms | 887.0 | PV is worth 11.2 % |
| Self v4, load and staging only | 2.275 ms | 944.1 | **82 % is the memory path** |

**The access pattern is not the limit.** A new probe reads the KV cache with
exactly the decode kernel's addressing (paged layout, block table, 16-byte
staging loads, the same lane-to-element mapping, the same grid) and does
nothing else. It reaches **1595-2100 GB/s** - at or above the 1611 GB/s
`torch.sum` read peak - and the curve is flat across one to four key tiles in
flight, so pipeline depth is not the limit either.

**Occupancy is not the limit.** The probe can reserve the same amount of
shared memory per CTA as the real kernel, which fixes how many CTAs stay
resident. At the kernel's own occupancy (3 warps per CTA, 2 CTAs per PEU =
6 warps per PEU, 32256 bytes) the probe still measures **1595 GB/s**; with no
shared memory reservation at all (24 warps per PEU) it measures 1598 GB/s.
Compressing the CTA to the vendor's 8192 bytes - 8 CTAs per PEU - changed the
champion by 0.5 GB/s.

**The vendor's real decode geometry is now known.** The host side of MetaX's
FA2 was disassembled down to the launch configuration
(`__mcPushCallConfiguration`, ABI confirmed against `mcc_entry.h` and the
runtime itself): the decode CTA is **64 threads (one 64-lane warp) with 8192
bytes of dynamic shared memory**, and the shared memory is exactly the K and V
tiles (`4 * kHeadDim * kBlockN`), so **Q lives in registers**. The self-written
CTA reserved 32256 bytes for the same two tiles plus a Q tile that nothing but
the fragment load needed.

**The champion.** `MXFA_NWARP=1` makes the CTA one warp that owns its own key
tile, matching the vendor's CTA shape; the Q fragments are read straight from
global memory into registers, and the K fragment is read with one 8-byte load
per dim tile instead of four 2-byte loads.

| Measurement | Result |
| --- | --- |
| Vendor FA2, same shape | 1368.5 GB/s |
| **Self v9 champion, `MXFA_NWARP=1`, split >= 4** | **857.0 GB/s**, `max_abs_err <= 3.05e-05` |
| Previous self champion (v4, NWARP = 3) | 798.0 GB/s |
| Gap to the vendor | 1.72x -> **1.60x** |

The 8-byte K fragment load alone is worth 5.1 %; the Q tile removal alone is
worth 0.4 % at NWARP = 3 but is what makes the NWARP = 1 geometry win.

The full record is in
[`C500_CEILING_TIME_BUDGET_20261127.md`](docs/C500_CEILING_TIME_BUDGET_20261127.md).

New in this session: `csrc_native/bench_ceiling_ab.py` (a multi-build A/B
ceiling bench that times several builds and the vendor in one process with
randomised interleaving), `csrc_native/probe_load_pipeline.cpp` with
`run_probe_load.py` (the access-pattern and occupancy probe), and the `v8` and
`v9` kernel families. Evidence: `docs/results/ab_round4_time_budget.json`,
`ab_round5_v8.json`, `ab_round6_v9.json`, `ab_round7_v9w1.json`,
`probe_load_pipeline.json`, `probe_load_occupancy.json`.

### Ceiling session five (2026-11-27): a branch in the staging loop, and 1359 GB/s

This session moved the champion from **857 to 1359 GB/s** (+58.8 %) and cut the
gap to the vendor FA2 from 1.60x to **1.011x**. The cause was not the memory
system, not the tensor core and not the shared memory: it was a **per-element
branch in the staging loop**.

**A staged-path probe.** `csrc_native/probe_stage.cpp` runs the decode
kernel's own addressing - paged KV, block table, 16-byte staging loads, the
same lane-to-element mapping, the same shared tile, the same barriers - and
switches its stages on and off (split 4, NWARP = 1):

| Stage | GB/s |
| --- | --- |
| load into registers, consume | 1520.8 |
| + store the tile into shared memory | 1509.7 |
| + barrier + read the tile back | 1493.5 |
| the kernel's pipeline (next tile loaded before the current tile is read) | 1502.0 |
| + the kernel's real fragment reads | 1366.3 |
| + the PV products | 1509.2 |
| + the full arithmetic | 1509.6 |

So the staging path costs 2 %, the fragment reads 9 %, and the arithmetic is
free - while the kernel measured 857 GB/s.

**The NWARP = 1 ablation ladder** agrees: removing every MMA and the softmax
gives 902.6 GB/s, removing the QK products 902.5, removing the PV products
902.8. The arithmetic is worth ~5 %; the staging path carries the rest.

**The branch.** The frozen staging helper guarded every staged element with the
sequence length and wrote an init value into the staging registers first:

```c
const int key = k0 + row;
kreg[j] = init;
vreg[j] = init;
if (key < seq_len) {          /* per element, per tile */
  ... resolve the page, compute the address ...
  kreg[j] = *(const LD *)(kbase + off);
}
```

`key` depends on the lane, so the guard is not warp-uniform: the eight
independent loads of a tile become a conditional block, and the tile loses the
memory-level parallelism that the probe's unconditional loads keep.
`MXFA_V10_NOPRED` replaces the guard with an unconditional load: the dense path
clamps the key to the last valid key, the paged path addresses the cache with
the two page ids of the tile. The keys that change are exactly the ones the
softmax masks out (`key < seq_len ? score : -3e38f`), their probability is
exactly zero, and the value that is loaded is finite, so the result cannot
change. The paged form needs a page size of at least 16 keys (the tile size),
so the binding rejects smaller pages instead of returning a wrong result.

**The tail is verified, not assumed.** The branch-free path was checked against
the branch-guarded path at six sequence lengths, and the error against the
vendor is identical in every case:

| Sequence length | Branch-guarded (split 4) | Branch-free (split 4) | max abs err (both) |
| --- | --- | --- | --- |
| 8191 | 858.3 GB/s | 1362.9 GB/s | 3.05e-05 |
| 8001 | 852.0 GB/s | 1352.6 GB/s | 3.05e-05 |
| 4097 | 812.2 GB/s | 1244.5 GB/s | 6.10e-05 |
| 33 | 62.9 GB/s | 63.1 GB/s | 2.44e-04 |
| 17 | 34.0 GB/s | 33.1 GB/s | 4.88e-04 |
| 1 | 2.1 GB/s | 2.0 GB/s | 0 |

**The last two per cent.** The V fragments do not depend on the softmax, but
the frozen code reads them after it, so their shared-memory latency sits on the
critical path between the QK and the PV products. `MXFA_V12_VFRAG_EARLY` reads
them at the top of the tile, where the loads overlap the QK products and the
softmax: 1332.1 -> 1359 GB/s. The champion build is therefore
`MXFA_NWARP=1 MXFA_V10_NOPRED=1 MXFA_V12_VFRAG_EARLY=1`.

**The new champion** (21 rounds, b64 / s8192 / gq8 / hd128 / page16,
`docs/results/ab_round17_final.json`):

| Measurement | Result |
| --- | --- |
| MetaX FA2, best split | 1374.0 GB/s (split 8) |
| MetaX FA2, split 4 | 1346.1 GB/s |
| **Self v9 + `MXFA_V10_NOPRED=1` + `MXFA_V12_VFRAG_EARLY=1`, NWARP = 1, split 4** | **1358.8 GB/s**, `max_abs_err = 3.05e-05` |
| Previous self champion (v9, branch-guarded staging) | 855.9 GB/s |
| Gap to the vendor (best vs best) | 1.60x -> **1.011x** |
| Gap to the vendor at the same split (4) | 0.99x - **faster** |

The split curve of the new champion: 1141.2 (1), 1249.6 (2), 1207.1 (3),
**1358.8 (4)**, 1328.7 (6), 1339.2 (8), 1320.8 (12), 1306.9 (16).

**The ceiling, recalibrated.** Hardware read peak 1611 GB/s; the same
addressing with no shared memory and no MMA 1521 GB/s; the same addressing with
the staging path and the fragment reads 1366 GB/s; **our champion 1359 GB/s** -
99.5 % of that layer; MetaX FA2 1374 GB/s. The champion is now inside the
fragment-read layer of the probe, and the remaining distance to the pure-move
ceiling is the fragment reads (9 %) and the arithmetic (5 %).

The full record is in
[`C500_CEILING_STAGING_PATH_20261127.md`](docs/C500_CEILING_STAGING_PATH_20261127.md).

New in this session: `csrc_native/probe_stage.cpp` with
`run_probe_stage.py` and `build_probe_stage.sh` (the staged-path probe),
`csrc_native/bench_split_parts.py` (decode and split-combine timed
separately - the merge is 1-4 % of the arm, not the hidden cost it could have
been), and the `MXFA_V10_NOPRED` / `MXFA_V12_VFRAG_EARLY` switches in the v9
kernel. The binding rejects a page size below 16 keys for the branch-free
build, and `scripts/merge_mma_profiles.py` now carries the shared-object digest
into a merged profile so the runtime can bind a profile to one exact build.
Evidence: `docs/results/ab_round11_ladder.json`,
`ab_round12_nopred.json`, `ab_round13_nopred_sweep.json`,
`ab_round14_vtranspose.json`, `ab_round15_vfragearly.json`,
`ab_round16_final.json`, `ab_round17_final.json`, `probe_stage3.json`,
`split_parts.json`, `tail_*.json`, `tailg_*.json`.

### The dispatch profile is rebuilt for the new champion

`docs/results/c500-mma-profile-ceiling-v6-2026-11-27.json` replaces the v5
table.  It is measured the same way as before - 140 exact shapes (batch 1-64,
KV 128-8192, GQA 4 and 8, head dimension 64 and 128, 8 KV heads, page 16), 100
rounds each, the MMA backend and the vendor timed in the same process against
the same tensors - but against the champion with the warp-per-group merge.

| | v4 (857 GB/s) | v5 (1359 GB/s) | v6 (1368 GB/s) |
| --- | --- | --- | --- |
| points | 212 | 250 | 264 |
| shapes routed to the MMA backend | 72 | 110 | **124** |
| coverage, head dimension 64 | 48/70 | 70/70 | **70/70** |
| coverage, head dimension 128 | 24/70 | 40/70 | **54/70** |
| coverage over all measured shapes | - | 78.6 % | **88.6 %** |

The cheaper merge is why the table grows: the MMA backend has to beat the
vendor by 5 % to be selected, and it now does so on 14 more head-dimension-128
shapes.

The profile is bound to one exact build: `mma_so`, `mma_variant` (`nwarp1`) and
the SHA-256 of the shared object.  The decoder adapter refuses a profile whose
digest does not match the extension it is about to load.  Checked live on the
C500 (`docs/results/runtime_profile_check.json`):

| runtime | result |
| --- | --- |
| champion + profile | the MMA backend is selected, `max_abs_err <= 2.44e-04`, all finite |
| any other build + profile | refused, `profile_so_sha256_mismatch`, stays on the vendor |
| champion, no profile | stays on the vendor |

`scripts/merge_mma_profiles.py` now carries the shared-object digest into a
merged profile, so a profile that covers two head dimensions keeps the runtime
identity check.

The build is byte reproducible: two consecutive builds of the champion from
the same source give the same SHA-256
(`47f532888dd538c7dbf067c8dcddb3053f0c9ce3e5f202a1ca55a62b6a1196a4`), so the
digest in the profile identifies the source commit, not a random build.

### Four variants re-tested under the branch-free staging path

The branch-free load changed the balance of the kernel, so the directions that
were rejected before it was found were measured again against the new
champion (15 rounds, same shape as the final A/B):

| variant | best GB/s | decision |
| --- | --- | --- |
| **champion: NWARP=1 + NOPRED + VFRAG_EARLY** | **1361.0** (split 4) | - |
| two shared staging buffers per warp (`MXFA_V9_ALT_BUF`) | 817.8 | rejected |
| two staging buffers in total (`MXFA_SINGLE_BUFFER=0`) | 854.2 | rejected |
| Q fragment re-read per dim tile (`MXFA_V10_QFRAG_LATE`) | 1174.3 | rejected |
| NWARP=2 + NOPRED + VFRAG_EARLY | 1332.0 (split 1) | rejected |

The shared-memory row stride was swept for the first time.  The fragment reads
are narrow - 32 two-byte reads for the PV products - and the address
arithmetic says the default stride (144 halves) puts four lanes on every bank
of the K read and of the V read.  Halving the conflict degree does not help:

| stride padding | stride | best GB/s | blocks per PEU |
| --- | --- | --- | --- |
| **16 (default)** | 144 | **1359.9** | 7 |
| 8 | 136 | 1359.0 | 7 |
| 24 | 152 | 1337.8 | 6 |
| 40 | 168 | 1336.5 | 6 |
| 56 | 184 | 1221.2 | 5 |

So the cost of the fragment reads is not the bank conflicts: it is the width of
the reads, which is fixed by the MMA fragment layout.  The only route left is a
register-level transpose of V, which the shared-memory transpose already
rejected twice.

`MXFA_V9_ALT_BUF` also needed a second fix: the alternating buffers are
addressed as `warp * BUFFER_COUNT + (it & 1)`, so with one buffer per warp the
index runs past the shared-memory allocation and the kernel writes outside the
shared window.  The C500 reports `mcErrorIllegalAddress` and the benchmark
dies.  The kernel now refuses that combination at compile time.

### Where the time actually goes inside the champion

The staged-path probe measured the ceiling in a separate, simplified kernel.
To find out where the *real* kernel spends its time, the fragment reads and
the arithmetic were removed from the champion itself (diagnostic builds, the
results are not attention outputs).  All arms at split 4, all without the
split merge, so they are directly comparable:

| build | GB/s | what it costs |
| --- | --- | --- |
| champion with the merge | 1363.3 | - |
| champion without the merge (control) | 1451.9 | the merge is **6.5 %** of the arm |
| V fragment read replaced by a constant | 1501.1 | the V fragment reads are **3.3 %** |
| K fragment read replaced by a constant | 1485.7 | the K fragment reads are **2.3 %** |
| both fragment reads replaced | 1513.8 | 4.1 % |
| no MMA and no softmax | 1586.0 | the arithmetic is **9.2 %** |

Two conclusions, both of them negative for the plans that were still open:

* **The transposed V layout is not worth building.**  The V fragment reads are
  32 two-byte loads per tile, and removing them entirely buys 3.3 %.  A
  register-shuffle transpose would have to pay for its shuffles out of that
  3.3 %, so the route is closed by measurement instead of by argument.
* **The split merge is the bigger target.**  It is 6.5 % of the arm and moves
  only a few megabytes, which puts it at roughly 100 GB/s while the decode
  kernel reads 1360 GB/s: it is instruction bound, not bandwidth bound.

Evidence: `docs/results/ab_round20_fragment_cost.json`.

### The split merge was the next target

The measurement above put the split merge at 6.5 % of the arm while it moves
only a few megabytes - about 100 GB/s, where the decode kernel reads
1360 GB/s.  It was instruction bound: v1 gave every output element its own
thread, and every thread recomputed the split weights - three integer
divisions with runtime divisors, `num_splits` log-sum-exp loads and
`num_splits` exponentials - for a value that the 128 threads of its group
share.

`MXFA_COMBINE_V3` gives every (batch, kv head, query head) group one 64-lane
warp.  The warp reads the split maxima and sums into shared memory, every
lane reduces them without overwriting the per-split values it still needs for
the weights, and the lanes then walk the head dimension with one element each.
The arithmetic order is the order of v1, so the merged result is bit for bit
v1's result - checked element by element (524288 elements, maximum difference
0.0).

| split | merge v1 | merge v3 | gain |
| --- | --- | --- | --- |
| 1 | 1138.5 | 1140.7 | +0.2 % |
| 2 | 1249.2 | 1250.9 | +0.1 % |
| 4 | 1359.2 | 1366.5 | +0.5 % |
| 8 | 1337.5 | 1363.6 | +2.0 % |
| 12 | 1323.1 | **1367.7** | +3.4 % |
| 16 | 1306.9 | 1343.3 | +2.8 % |

The split curve is flatter now and peaks at split 12: **1367.7 GB/s against
the vendor's 1373.5**, 0.4 % apart.  The error against the vendor is unchanged
at 3.05e-05, and at the six tail lengths (1, 17, 33, 4097, 8001, 8191) the
new merge reports the error of the old one, element for element.

Measured on its own, the new merge costs 18.6 us at split 1 and 43.3 us at
split 16 (`docs/results/split_parts_v3.json`) - 1.0 % to 2.9 % of the arm.
The interleaved harness measures 6-7 % for the merge before the change and
3.5 % after, because the merge runs right after a decode that left the L2
full of dirty scratch lines; the gap between the two numbers is the price of
the interleaving, not of the kernel.

A first version of the merge reduced the split maxima with a warp shuffle and
then used the reduced value as the per-split maximum, so every weight became
one and the merge was wrong.  The element-wise comparison against v1 is what
caught it.

Evidence: `docs/results/ab_round21_combine.json`,
`ab_round22_combine_fixed.json`, `tailh_*.json`.

### Ceiling session six (2026-11-27): the split merge is a launch cost, not an arithmetic cost

The session before this one left the champion at **1367.7 GB/s** and pointed at
the split merge as the last big item: 6.5 % of the arm, for a kernel that moves
25 MiB.  This session attacked it twice and both attacks were rejected by
measurement, and the rejection changed the ceiling model.

**The harness copy was hiding in the attribution.**  The interleaved harness
times `output.float().clone()` inside the timed region of every arm that is
checked for quality, and the arms that skip the merge also skip that copy, so
the difference between the two arms was the merge *and* the copy - and the
two had never been separated.  Two new benches separate them
(`csrc_native/bench_launch_gap.py`, `csrc_native/bench_merge_insitu.py`):

| split | decode | second launch | merge, total | merge, work |
| --- | --- | --- | --- | --- |
| 4 | 1480.0 us | 3.1 us | 23.9 us | 20.8 us |
| 8 | 1478.3 us | 3.8 us | 31.0 us | 27.1 us |
| 12 | 1457.6 us | 4.1 us | 41.7 us | 37.6 us |

So the merge is **1.6 % of the arm** and a second kernel launch costs **3 to
4 us**, and the rest of the 6.5 % that the earlier sessions charged to the
merge was the harness's own copy: **about 68 us, 4.3 % of the arm**, paid by
every arm that is checked for quality.

With the copy taken out of the timed region the operator numbers are:

| arm | with the harness copy | operator only |
| --- | --- | --- |
| vendor FA2, split 8 | 1373.3 GB/s | 1431.9 GB/s |
| **champion, split 12** | 1367.9 GB/s | **1432.9 GB/s** |

The champion is level with the vendor at the operator level and ahead by
0.07 %.  The earlier statement that the copy costs 0.06 % to 0.17 % was wrong:
the operator-only arms had not been enabled, because the flag that enables
them was not passed on the command line.

**The merge is not read-latency bound.**  `MXFA_COMBINE_V4` reads the split
partials in chunks of sixteen instead of one load per iteration, so that
sixteen loads are in flight instead of one.  The merged value is bit for bit
the old value (524288 elements, maximum difference 0.0) and the speed is
unchanged: 1359.6 GB/s at split 12 against 1368.2 GB/s for the champion, i.e.
0.6 % *slower*.  The merge kernel was therefore not waiting for the partials;
it was paying for the launch, the ramp of a second grid and the tail.

**The merge cannot be fused into the decode kernel.**  All splits of a group
already run in one launch - the split index is the z dimension of the grid - so
the CTA that arrives last could merge the group itself.  `MXFA_FUSED_MERGE`
does exactly that: an arrival counter in the unused third field of the
log-sum-exp slot of split 0, a release fence before the counter, an acquire
fence after it, volatile reads of the other splits' partials, and the merge
kernel turned into a no-op.  The result is correct - the error against the
vendor stays at 3.05e-05, the same as the champion - and it is much slower:

| split | champion | fused merge | change |
| --- | --- | --- | --- |
| 1 | 1140.7 | 1131.1 | -0.8 % |
| 2 | 1252.0 | 1212.7 | -3.1 % |
| 4 | 1366.7 | 1249.4 | -8.6 % |
| 8 | 1364.3 | 1158.8 | -15.0 % |
| 12 | 1368.4 | 1085.8 | **-20.6 %** |
| 16 | 1340.9 | 1019.7 | -23.9 % |

The compiler resource report rules out the obvious explanation: the fused
build uses 210 MTregisters against the champion's 212, has a zero byte stack
frame and the same static maximum of 8 warps per PEU, so nothing spilled and
the occupancy did not change.  Two diagnostic builds of the same branch
(`MXFA_FUSED_MERGE_PROBE`, `MXFA_FUSED_MERGE_NOMEMSET`) split the cost in
two.  At split 12 the arrival protocol alone - the fences, the counter, the
broadcast and the clearing of the counters - costs **276 us**, the clearing
itself **22 us** of that, and the merge work inside the kernel **124 us**
more:

| build | split 12 | against the champion |
| --- | --- | --- |
| champion | 1568.5 us | - |
| fused, probe without the merge work | 1844.8 us | +276 us |
| fused, probe without the counter clearing | 1822.8 us | +254 us |
| fused, complete | 1978.5 us | +410 us |

The separate merge kernel does the same work in **42 us**.  So the arrival
protocol alone costs more than the whole merge it replaces, and the merge
work inside the kernel costs three times what the separate kernel spends on
it, because the separate kernel gives one 64-lane warp to every group - 4096
warps for this shape - while the fused version gives the merge of eight
groups to the single last CTA of each (batch, kv head): 512 CTAs, 32768
threads, and 192 partials per lane.  The fused merge is rejected on both
counts, and the probe builds are kept so that the split stays reproducible.

**The ceiling model after this session.**  The four layers stand, with the
merge priced in:

| Layer | GB/s |
| --- | --- |
| Streaming read peak | 1611 |
| Same-address copy | 1521 |
| Staging + barrier + fragment reads, no arithmetic, no merge | 1586 |
| **Self champion, split 12** | **1368.4** |
| Vendor FA2, same shape | 1367.4 (1369.1 / 1373.7 in the same-day runs) |

The champion is at 86.3 % of the staging ceiling and 84.9 % of the streaming
peak.  The two attacks on the merge have closed the "make the merge cheaper"
direction: it is neither arithmetic bound (v3 was already worth only +3.4 %)
nor read-latency bound (chunking changes nothing) nor fusable (the parallelism
collapses).

**The champion's source is unchanged.**  The two rejected variants live in
`csrc_native/mma_decode_kernel_v15.cpp` with their own build script, so
`csrc_native/mma_decode_kernel_v9.cpp` is still the source of the champion.
Rebuilding the champion from it on the C500 reproduced
`47f532888dd538c7dbf067c8dcddb3053f0c9ce3e5f202a1ca55a62b6a1196a4` byte for
byte, so the digest that the dispatch profile is bound to still anchors to the
source.

Evidence: `docs/results/ab_round24_mergechunk.json`,
`docs/results/ab_round25_fusedmerge.json`.

### Ceiling session seven (2026-11-27): the occupancy curve, and the last route closed by measurement

The last open direction of the ceiling work was a register-level transpose of
V. The MMA wants four keys at one dimension, the shared tile holds one key
with many dimensions, so the V fragment costs 32 two-byte loads per key tile.
The route was open because it would also take the V tile out of shared memory
and give the kernel more resident warps.

**The occupancy half of that argument does not hold.** `csrc_native/mma_decode_kernel_v16.cpp`
is the champion source plus one switch, `MXFA_SMEM_PAD_BYTES`, which adds
unused dynamic shared memory to the launch and changes nothing else: the same
addresses, the same staging, the same fragments, the same MMA, the same
output, and one variable - the number of resident CTAs per PEU.

| resident CTAs per PEU | shared bytes | GB/s (operator, split 12) | against the champion |
| --- | --- | --- | --- |
| **7 (the champion)** | 9216 | **1433.0** | - |
| 5 | 12288 | 1297.9 | **-9.4 %** |
| 4 | 16384 | 1154.3 | **-19.4 %** |

Seven resident warps saturate the memory system, the eighth buys nothing, and
a missing warp costs about 4.7 %. The shared-memory footprint is not what the
kernel is short of, so the transpose of V could not have paid for itself.

**The eight-CTA configuration exists, and it does not pay.** The only way to
eight CTAs is a row stride of exactly 128, which puts the sixteen rows of the
K fragment read on one bank and costs 23.7 %. The conflict is removable
without changing the footprint: the element (row, col) can be stored at the
column `col ^ (8 * (row & 15))`, a permutation that only touches the bits
above the two that a four-half group needs, so the 16-byte staging stores,
the 8-byte K fragment reads and the 2-byte V fragment reads all stay aligned
(`MXFA_SWIZZLE`, v16). The swizzled build is correct (error 3.05e-05 against
the vendor) and it removes the conflict, but the extra resident warp is worth
about one per cent: +0.95 % at split 8 and -0.4 % at the champion's own split
count. The padding of the stride and the seventh CTA are the same decision,
and the champion holds the better side of it.

**Where the last 9.7 % goes.** Three probes decompose the gap between the
champion (1433.3 GB/s, operator level, split 12) and the arithmetic-free
bound of 1586.0 GB/s. Every probe is wrong by construction; what is left is
the cost of the thing it removed:

| probe | GB/s (operator, split 12) | what it removes |
| --- | --- | --- |
| the champion | 1433.3 | - |
| the V fragment read as one 8-byte load per dim tile | 1441.6 | 24 of the 32 narrow loads: **+0.6 %** |
| the QK product replaced by a constant | 1442.4 | the eight QK MMAs and the softmax: **+0.6 %** |
| the PV product replaced by a constant | 1435.5 | the eight PV MMAs: **+0.2 %** |

The tensor core is nearly free (0.8 % for sixteen MMAs per key tile), and
the fragment reads are not the instruction count either - widening them is
worth 0.6 %. What is left is their latency: the fragment read is issued at
the top of the tile loop, the QK products and the softmax that would cover
its latency cost almost no time, and the single shared staging buffer means
the next tile cannot be read before the current tile's MMA has consumed it.

Two earlier records were wrong and are corrected here:

- **The shared-memory stride is load bearing.** The stride sweep of the
  earlier ceiling session (padding 8 to 56, all at seven CTAs or fewer)
  concluded that the bank conflicts are free - "halving the conflict degree
  changes nothing (1359.0 vs 1359.9 GB/s)" - and the ceiling document
  repeated that conclusion, although this changelog had already recorded the
  opposite for the v1.5 candidate ("removing shared-memory stride padding,
  median -17.28 %, slower in 16 of 16 cases"). The sweep never built the one
  stride that matters, the unpadded 128, and that build is 23.7 % slower
  than the champion.
- **Two tiles in flight is not free.** `MXFA_V4_PREFETCH_DEPTH=2` had already
  been rejected here on speed (649.9 versus 664.7 GB/s), but the ceiling
  document recorded it as "no effect" - a build that never enabled the
  switch. Measured properly on the champion build it is 1242.7 against
  1433.3 GB/s, **-13.3 %**.

Evidence: `docs/results/ab_round31_occupancy.json`,
`docs/results/ab_round32_occupancy_up.json`,
`docs/results/ab_round34_probes.json`,
`docs/results/ab_round35_swizzle.json`.

### Ceiling session eight (2026-11-27): the capture path, and a defect the operator level could not see

The ceiling work of the previous sessions is operator level. On a real vLLM
0.17 worker the decode phase runs inside a **captured CUDA graph**, and there
the advantage measured so far never reached the server: the dispatch profile
selects the backend by an *exact* shape match, an exact match needs the KV
length, and the KV length is a device value. Reading it is a device-to-host
synchronisation, which is illegal during a capture, and the decision would be
baked at capture time while the KV length keeps growing anyway. The capture
therefore always fell back to the vendor.

**The routing table.** `scripts/build_graph_profile.py` turns the sweep into a
host-side table whose key is the shape class (batch, gqa, head_dim). A class is
routed to the tensor-core backend only when the chosen split count wins by the
routing gate at **every** swept KV length of that class, so the baked decision
cannot fall out of the gate while the KV length grows. For the champion
(`docs/results/graph_profile_v6.json`, bound to the champion's sha256) the
table has 28 classes: **19 go to the tensor-core backend, 9 stay on the
vendor**. The decision during a capture reads that table and touches nothing
else on the device.

**The real worker confirms that the capture takes it.** A Qwen3-4B run with
`cudagraph_capture_sizes=[1,2,4]` recorded **108 `mma_split_decode` events,
all of them `graph_profile_class_match`** - 36 layers x 3 capture sizes - and
the split counts were the ones in the table (32 for the one and the two
request captures, 16 for the four request capture).

**The validation found a defect that the operator level could not see.** The
first captured run was wrong: the generated text differed from the vendor
baseline in the very first token. The bisect located it. The defect was
neither the tensor-core kernel nor the split merge - the same kernel is
correct in eager mode on the same worker, with a maximum absolute error of
1.5e-05 against the reference - it was the capture path of the bridge: the
bridge classified a call as a padded decode when it had one metadata row and
fewer rows than query tokens, and a prefill has exactly that shape. The
prefill was therefore sent to the paged decoder, which computed the
attention of a single token instead of the whole prompt.

The fix rejects a call that carries prefill tokens before the padded-decode
heuristic runs, and the bridge falls back to the vendor implementation for it.
After the fix the same run reproduces the vendor baseline **token for token**,
with and without the tensor-core backend in the capture, at a 256 token and at
an 8128 token prompt.

Evidence: `docs/results/vllm_worker_mma_capture_fixed.json`,
`docs/results/vllm_worker_graph_path_fixed.json`,
`docs/results/vllm_worker_mma_capture_prefill_bug.json`,
`docs/results/vllm_worker_nomma_capture_prefill_bug.json`,
`docs/results/vllm_worker_vendor_eager.json`,
`docs/results/graph_profile_v6.json`.

**What the operator level is worth end to end.** The same worker, the same
model, an 8128 token prompt and 64 decode tokens, the decode throughput
measured on a prefix-cache hit:

| run | decode tokens per second | identical to the vendor |
| --- | --- | --- |
| vendor, captured (twice) | 101.45 / 100.21 | the baseline |
| tensor-core backend in the capture (twice) | 99.07 / 98.66 | yes |

The captured tensor-core path is **1.9 % slower** than the vendor, while the
same shape is 16 % faster at the operator level.  The attention is only 8.5 %
of a decode step at that context length (1.21 GB of KV per step against a
9.9 ms step), so the operator win is worth +1.4 %; the missing 3.3 % is about
9 us per layer, which is the size of the **split merge**.  The merge's work
grows with the split count and not with the KV length, and the champion's
merge has no specialised template for 32 splits (`MXFA_COMBINE_V3`
specialises 1, 2, 4, 8 and 16), so the production split count runs the
generic loop.  This is the next measurement.

Evidence: `docs/results/vllm_worker_tp_vendor_1.json`,
`docs/results/vllm_worker_tp_vendor_2.json`,
`docs/results/vllm_worker_tp_mma_1.json`,
`docs/results/vllm_worker_tp_mma_2.json`.

**The product level ceiling of the tensor-core decode backend is zero.** The
routing table was built from a sweep that stopped at 8192 keys, and the KV
envelope is not a formality: the decision is baked at capture time while the
KV length keeps growing.  Extending the sweep to 16384 and 32768 keys, for
every batch the table routes, changes the table completely:

| class (batch, gqa, head_dim) | worst case over KV 128..32768 | route |
| --- | --- | --- |
| (1, 4, 128) | **-23.65 %** | vendor |
| (1, 8, 128) | -23.81 % | vendor |
| (2, 4, 128) | +3.59 % | vendor, below the gate |
| (4, 4, 128) | +0.47 % | vendor, below the gate |
| (16, 4, 128) | +2.28 % | vendor, below the gate |
| (32, 4, 128) | +1.82 % | vendor, below the gate |
| (64, 4, 128) | +2.50 % | vendor, below the gate |

**14 classes, 0 to the MMA backend, 14 to the vendor**
(`docs/results/graph_profile_v8.json`).  The MMA backend wins where the
decode is latency bound (a short KV and a small batch, up to +37 % at KV
2048) and loses where it is bandwidth bound (up to -24 % at 32768 keys,
where the vendor's kernel is already at the bandwidth limit and our split
merge is overhead on top).  Those are the two ends of the product: where the
MMA backend wins, the attention is a small share of a decode step and cannot
become an end to end win; where the attention dominates, the MMA backend
loses.  The operator level record of this project is real and it is not a
product win.

**The serving regime found a hard fault, and the guard for it costs a quarter
of the kernel.** Sixty four concurrent requests crashed the engine with an
illegal address inside the MMA decode kernel.  A CUDA graph capture runs the
kernel once with the dummy metadata of the capture, and that dummy block
table holds page ids outside the KV cache: reading them is an illegal
address, not a wrong number.  The guard is a page id clamp in the kernel
(`MXFA_CLAMP_PAGE`, v16, off by default).  It is numerically free (error
against the vendor unchanged at 3.05e-05) and it costs **+34 %** at batch 64
and **+27 %** at batch 1, because the clamp puts a data dependency between
the page id load and the address it feeds and the kernel is memory bound.
The branchless form is no better than the branch.

Evidence: `docs/results/graph_profile_v8.json`,
`docs/results/v7_long_kv_sweep.json`, `docs/results/v8_long_kv_sweep.json`,
`docs/results/vllm_worker_clamp_b64.json`,
`docs/results/vllm_worker_clamp_b1.json`,
`docs/results/vllm_worker_serve_mma_clamped.json`,
`docs/results/vllm_worker_serve_vendor_1.json`.

**The end to end gap is closed, and the instrument was what was wrong.** The
end to end record said the tensor-core decode backend was 1.9 % slower than
the vendor in a real worker, while the operator level benchmark said it was
8.4 % faster; the difference was about 11 us per layer and nothing explained
it.

A differential measurement settles what an operator costs inside a worker.
`MXFA_NULL_ATTN=1` removes the attention operator from the captured graph and
writes zeros instead, so the step time that is left is the model without the
attention, and the difference between that and a step that runs an operator is
the price of the operator in the conditions a worker runs in.  Qwen3-4B, 8128
prompt tokens, 64 decode steps, one request, CUDA graphs:

| arm | tok/s | ms/step | the attention operator | per layer |
| --- | --- | --- | --- | --- |
| the MetaX vendor backend | 100.19 | 9.981 | 1.999 ms | 55.5 us |
| our backend, the vendor operator | 99.95 | 10.005 | 2.023 ms | 56.2 us |
| our backend, the tensor-core operator | 98.61 | 10.141 | 2.159 ms | 60.0 us |
| our backend, **no** attention operator | 125.27 | 7.982 | - | - |

The bridge is free - our backend with the vendor operator costs 0.24 % against
the MetaX backend, so the adapter, the routing table and the captured graph
are not where the time went.  The operator is **20 to 22 % of a decode step**
at 8k, not the 8.5 % the earlier estimate assumed.  And the tensor-core
operator was 4.5 us per layer more expensive than the vendor's.

The reason is the instrument.  The operator level benchmark times an operator
between two CUDA events, and the **host side launch latency of the first
kernel is inside that window**: the device is idle when the event is
processed and waits for the launch to arrive.  That latency is not the same
for every arm - the tensor-core path goes through two extension calls with
twenty arguments each, the vendor path through one Python call - so the bias
sits on both sides of every comparison and it is larger than the effect being
measured.  At the production shape the eager window says the tensor-core
operator is **12.8 % faster** than the vendor's and the graph replay says
**1.7 %**, and the graph replay is the condition a worker runs in.
`csrc_native/bench_prod_ab.py --mode graph` is the faithful instrument, and
`integrations/vllm/opbench.py` now uses the same capture.

With it the operator decomposes.  The tensor-core **decode kernel alone is 12
to 24 % faster** than the vendor operator, and the **split merge takes all of
it**: 8.7 us at 32 splits and 13.3 us at 64 splits.  The reason is structural:
the merge gives one warp to every (batch, KV head, query head) group, so the
single request regime has **32 warps** for it while the serving regime has
2048.  With 32 warps on a device that holds hundreds, the merge is latency
bound, and it is the only part of the operator that is.

Two attacks on the merge were implemented and measured in that regime, and
both are rejected: the **chunked merge** (`MXFA_COMBINE_V5`, v16), which reads
the split partials in chunks so that several loads are in flight and keeps the
accumulation order bit for bit, is 5 to 9 % slower - the chunk needs 170
registers at 64 splits and leaves two resident warps per PEU; and the **merge
block shape** (`MXFA_COMBINE_WARPS`, v16) is worth 1.2 % and nothing.

The **warp ladder** was measured in that regime for the first time.  The
champion is built with one warp per CTA because the serving regime is
bandwidth bound; in the single request regime the same kernel reaches
490 GB/s against the 1433 GB/s it reaches with a batch of 64, and the limit is
the number of warps.  Two warps per CTA with 32 splits, or one warp per CTA
with 64 splits, are **8 to 9 % faster than the vendor operator** at the
production shape.  At 32768 keys the best is two warps per CTA with 64 splits
and no merge at -2.7 %, and with the merge +6.6 %: the long KV regime is still
the vendor's.

**What does not change.**  The product level record stands: over the full KV
range the routing table sends every class to the vendor.  What changes is the
reason, and there are two open items.

At the production shape the tensor-core operator is faster than the vendor's:
6.7 % with sequential pages and 2.4 % with the scattered pages of a real
pool, against the +8.5 % of the champion with the 32 splits that the routing
table had.  **The 32 splits were the 2.4 % that the backend was behind.**
Three runs per arm, Qwen3-4B, 8128 prompt tokens, 64 decode steps, one
request, CUDA graphs:

| arm | runs | mean tok/s | against the vendor |
| --- | --- | --- | --- |
| the MetaX vendor backend | 100.26, 101.73, 102.00 | 101.33 | - |
| our backend, the champion, 32 splits | 98.93 (+ 99.07, 98.66) | 98.89 | **-2.4 %** |
| our backend, the champion, 64 splits | 101.54, 100.92 | 101.23 | -0.1 % |
| our backend, two warps per CTA, 32 splits | 101.02, 101.38, 101.33 | 101.24 | -0.1 % |

With the corrected split count the backend reaches **parity** with the vendor
at the production shape.  The operator level advantage is real; the split
merge is what stands between it and the end to end step.

The two open items: the **routing table has to be rebuilt** with the graph
replay, because the sweeps its ratios come from had the host side launch
latency inside the timing window, and the **warp count has to become part of
the routing decision**, because one warp per CTA is the right choice in the
serving regime and two warps per CTA is the right choice in the single
request regime - and they are different builds.

Evidence: `docs/results/e1_vendor_graph.json`,
`docs/results/e2_graph_nomma.json`, `docs/results/e3_graph_mma.json`,
`docs/results/e5_graph_null.json`, `docs/results/e6_eager_null.json`,
`docs/results/vllm_worker_opbench_b1.json`,
`docs/results/prod_ab_merge.json`, `docs/results/prod_ab_splits.json`,
`docs/results/prod_ab_v5merge.json`,
`docs/results/prod_ab_merge_shape_8192.json`,
`docs/results/prod_ab_nwarp_8192.json`,
`docs/results/prod_ab_nwarp_32768.json`,
`docs/results/prod_ab_scatter_sequential.json`,
`docs/results/prod_ab_scatter_scatter.json`,
`docs/results/f1_vendor.json`, `docs/results/f2_s32.json`,
`docs/results/f4_nw2_s32.json`, `docs/results/g1_vendor.json`,
`docs/results/g1_nw2s32.json`, `docs/results/g1_nw1s64.json`,
`docs/results/g2_vendor.json`, `docs/results/g2_nw2s32.json`,
`docs/results/g2_nw1s64.json`.

### Ceiling session nine (2026-11-27): a cooperative split merge, and a routing table that names a build

The previous session closed the end to end gap and left one thing open: the
split merge gives one warp to every (batch, KV head, query head) group, so in
the single request regime the whole merge runs on **32 warps** and every one
of them walks the splits one dependent load at a time.  The merge moves one
megabyte there, which is 0.7 us at the measured 1433 GB/s, so it is **latency
bound**: 64 dependent loads of about 130 ns.  The chunked merge of the
previous session shortened the chain inside one warp and paid for it in
registers.

**v7 is a new kernel family for the merge** (`MXFA_COMBINE_V7`,
`MXFA_COMBINE_V7_WARPS`, v16).  It splits the split dimension across the
warps of a CTA: warp *w* takes the splits *w*, *w + WARPS*, ..., so the chain
of a warp is `ns / WARPS` loads long and the loads of one warp do not depend
on each other.  The warps reduce their partial sums through the shared memory
at the end, one CTA handles one group, and the maximum over the splits is
reduced inside every warp with a shuffle, so the weights need no barrier.
The kernel is 30 registers and 2576 bytes of shared memory.

**The measurement, at the production shape** (batch 1, 8192 keys, 4 query
heads per KV head, 8 KV heads, head dim 128, scattered pages, CUDA graph
replay, L2 flushed before every timed call):

| arm | operator | against the vendor | the merge costs |
| --- | --- | --- | --- |
| the MetaX vendor backend | 82.4 us | - | - |
| our decode, the v3 merge, 64 splits | 81.2 us | -1.55 % | 12.6 us |
| our decode, the v7 merge, 2 warps | 81.7 us | -0.93 % | - |
| our decode, the v7 merge, 4 warps | 77.3 us | **-6.21 %** | 9.2 us |
| our decode, the v7 merge, 8 warps | 75.8 us | **-8.07 %** | 7.2 us |
| our decode, no merge at all | 68.6 us | -16.77 % | - |

The merge is 43 % cheaper and the operator **crosses the 5 % routing gate at
the production shape for the first time**.  The arithmetic is the weighted sum
of v1 with the splits summed warp by warp, so it is not bit for bit v1's; the
worst element differs from the v3 merge by 5.96e-08 and the worst element of
the output still differs from the vendor by 3.05e-05, the same as before.  The
error gate of the routing table is 1e-3.

**The merge is the wrong shape where it is bandwidth bound.**  Eight warps of
a CTA read eight different splits at the same time, and a memory system that
is already saturated prefers one stream.  The crossover is a group count and
it is measured (batch 1 to 64 at 8192 keys, 64 splits, the same instrument):
the cooperative merge is 6.25 %, 5.39 %, 2.56 % and 1.40 % **faster** than the
v3 merge at 32, 64, 128 and 256 groups and 1.26 %, 1.86 % and 2.46 %
**slower** at 512, 1024 and 2048 groups.  `MXFA_COMBINE_V7_MAX_GROUPS` is
therefore 256, and the adaptive build is `mxmmadecv16_v7b8g256.so`.  The
decision is a host side one on the batch and the head counts, so it is baked
into a captured graph without touching the device.

**The routing table now names a build, not only a split count.**  The variant
of the merge and the warp count of the decode are compile time properties of
the shared object, so `scripts/build_graph_profile.py` keeps the best
`(split count, build)` per shape class and its output carries the build of
every class and the map from a build name to its file.  The adapter loads the
shared object that the class names; a table without builds keeps working and
falls back to the selected build.  The sweep that feeds it is
`csrc_native/bench_route_table.py`, which measures the way a worker runs it:
the operator is replayed out of a CUDA graph, the L2 is flushed before every
timed call and the pages are scattered the way a real pool hands them out.

**Two bugs that the measurement caught, both about the hardware and not about
the algorithm.**  The warp of this kernel is **64 lanes** wide, so the maximum
reduction needs the butterfly `32, 16, 8, 4, 2, 1`; the first version started
at 16, reduced only half of the lanes, and left the two halves of a group with
different maxima.  And a CTA of one warp has 64 threads while the head
dimension is 128, so the first version never wrote half of the output.  A
third difference was a build flag: `MXFA_WARP_BARRIER` replaces the
`__syncthreads()` of the staging step with a `__syncwarp()`, which is correct
for a CTA of one warp and 7 % faster there.  The first v7 builds did not carry
it and their decode looked 7 % slower than the champion's; the control that
settled it was the same source with the v7 merge switched off, whose decode
was exactly as slow.

**The routing table now names a build, not only a split count.**  The variant
of the merge and the warp count of the decode are compile time properties of
the shared object, so `scripts/build_graph_profile.py` keeps the best
`(split count, build)` per shape class and `scripts/build_graph_profile.py`'s
output carries the build of every class and the map from a build name to its
file.  The adapter loads the shared object that the class names; a table
without builds keeps working and falls back to the selected build.  The
sweep that feeds it is `csrc_native/bench_route_table.py`, which measures the
way a worker runs it: the operator is replayed out of a CUDA graph, the L2
is flushed before every timed call and the pages are scattered the way a real
pool hands them out.

Evidence: `docs/results/v7_merge_b1_8k.json`,
`docs/results/v7_merge_b1_32k.json`, `docs/results/v7_merge_b64_8k.json`,
`docs/results/v7b_b1_8k.json`, `docs/results/v7b_b1_32k.json`,
`docs/results/v7b_b64_8k.json`,
`docs/results/v7_crossover_b1.json`, `docs/results/v7_crossover_b2.json`,
`docs/results/v7_crossover_b4.json`, `docs/results/v7_crossover_b8.json`,
`docs/results/v7_crossover_b16.json`, `docs/results/v7_crossover_b32.json`,
`docs/results/v7_crossover_b64.json`.

**The end to end record: the first product level win of the tensor-core
decode backend.**  Qwen3-4B, 8128 prompt tokens, 64 decode tokens, one
request, CUDA graphs with the capture sizes 1, 2 and 4, three runs per arm,
the same worker for every arm.  The dispatch log of every arm recorded 108
`mma_split_decode` events, all of them `graph_splits_override` with 64 splits.

| arm | the runs | mean tok/s | against the vendor |
| --- | --- | --- | --- |
| the MetaX vendor backend | 99.06, 101.99, 101.73 | 100.93 | - |
| our backend, the v3 merge, 64 splits | 101.09, 101.39, 101.15 | 101.21 | +0.28 % |
| our backend, the **v7 merge**, 64 splits | 103.06, 102.88, 102.92 | **102.95** | **+2.00 %** |

The cooperative merge is +1.72 % over the v3 merge (1.95 %, 1.47 % and 1.75 %
in the three repeats, so the sign does not depend on the run) and it turns the
backend from parity into a win: **+2.00 % against the MetaX vendor end to
end**.  The gain is 5.4 us per layer of the merge, which is what the operator
level measured (12.6 us down to 7.2 us).

**A methodology note, because the first attempt produced a number that looks
like a result.**  The first version of the measurement used `--mma-mode
force`, and in that mode the worker does not see the split limit, so the
capture fell back to a single slice: the decode ran on eight CTAs and the arm
measured 81.73 tok/s.  The dispatch log shows it - the capture reported
`selection=forced, kv_splits=1` - but the number reads as a slow backend
rather than as a broken setup.  The mode is `auto` and the split count comes
from `MXFA_GRAPH_SPLITS`, and a run only counts when the dispatch log shows
`graph_splits_override`.

Evidence: `docs/results/v8_1_vendor.json`, `docs/results/v8_1_v3s64.json`,
`docs/results/v8_1_v7b8s64.json`, `docs/results/v8_2_vendor.json`,
`docs/results/v8_2_v3s64.json`, `docs/results/v8_2_v7b8s64.json`,
`docs/results/v8_3_vendor.json`, `docs/results/v8_3_v3s64.json`,
`docs/results/v8_3_v7b8s64.json`.

### Ceiling session ten (2026-11-27): the routing table, and the request it has to serve

The table of session nine routed **nothing**, and the reason was the rule and
not the kernel.  The rule asked a shape class to win by the gate at **every**
swept KV length, which is a *sufficient* condition for a baked graph decision
to stay valid while the KV length grows, but it is stricter than a served
request needs: a request runs one decode step at each KV length from `P+1` to
`P+T`, the steps at the short end are a few of many, and they are also the
cheapest ones.

**The lifetime rule judges the decision the way the request experiences it.**
`scripts/build_graph_profile.py` gained `--mode lifetime` and `--request P:T`
(repeatable).  It weights every step of the request by the time it takes, and
the score of an arm is its **worst profile**, because one baked decision serves
every request of the deployment.  The time of an unswept KV length is
interpolated linearly between the swept ones: the decode time grows linearly
with the KV length, and where the real curve is convex the chord understates
the true time, which understates the speedup of the candidate.

**The measurement.**  The KV grid of the single request shape was extended and
re-measured in one single run of fifteen rounds (batch 1, gqa 4, 8 KV heads,
head dim 128, graph replay, L2 flushed before every timed call, scattered
pages): 128, 512, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384,
24576 and 32768 keys.  The best arm wins from 512 to 12288 keys and loses
beyond it, and the winning split count moves once, from 32 to 64 splits, at
about 2500 keys.

| the KV window of the deployment | classes on the MMA backend |
| --- | --- |
| 128 to 32768 keys | 0 of 14 |
| 512 to 12288 keys | 0 of 14 |
| 1024 to 12288 keys | 1 of 14 - batch 1, gqa 4, 64 splits, the v7b8 build, worst case +6.56 % |
| 1024 to 8192 keys | 2 of 14 - the same class at +7.45 % and gqa 8 at +8.25 % |

The lifetime rule with the four request profiles of a chat deployment (512
prompt and 256 generated tokens, 1024 and 512, 2048 and 512, 4096 and 1024)
routes **2 of 14**: batch 1 with gqa 4 to 64 splits and the v7b8 build, +6.60 %
in the worst profile and +12.74 % in the 2048/512 profile, and batch 1 with
gqa 8 to 32 splits and the same build, +5.60 % and +11.34 %.  Both rules choose
the same decision for the production shape.  **This is the first routing table
that routes anything.**  Every class with two or more concurrent requests stays
on the vendor, and so does the long KV end above 12288 keys.

Evidence: `docs/results/route_table_b1_full.json`,
`docs/results/route_table_d128.json`,
`docs/results/route_table_mid_kv.json`,
`docs/results/graph_profile_v10.json`,
`docs/results/graph_profile_v10_envelope.json`.

**And the end to end run, with the table deciding.**  The run of session nine
set the split count of the capture with `MXFA_GRAPH_SPLITS=64`, which measures
the kernel and not the product.  This run removes the variable: the table is
the only thing that decides.  Qwen3-4B, 8128 prompt tokens, 64 decode tokens,
one request, CUDA graphs with the capture sizes 1, 2 and 4, the vendor and the
table alternating inside every repeat, three runs per arm.

| arm | the runs | mean tok/s | against the vendor |
| --- | --- | --- | --- |
| the MetaX vendor backend | 101.886, 101.378, 101.305 | 101.52 | - |
| our backend, **the routing table deciding** | 103.178, 102.814, 102.861 | **102.95** | **+1.41 %** |

The three repeats give +1.27 %, +1.42 % and +1.54 %.  The dispatch log is the
evidence that the table decided: every capture arm recorded 36
`mma_split_decode` events, all of them `graph_profile_class_match` with 64
splits, and the capture report lists the class
`[64, 'graph_profile_class_match']`.  36 is 36 layers times the one capture
size that the table routes - the table has no class for batch 2 and batch 4, so
those captures stay on the vendor, which is the correct answer.  The output
of every run matches the vendor's token for token.

Evidence: `docs/results/v10_vendor_1.json`, `docs/results/v10_vendor_2.json`,
`docs/results/v10_vendor_3.json`, `docs/results/v10_table_1.json`,
`docs/results/v10_table_2.json`, `docs/results/v10_table_3.json`.

### Ceiling session eleven (2026-11-28): what can be advanced without a device

The C500 of this session is rented out, so this session did not measure
anything.  It established what can still be established without a device, and
it closed a hole in the product that only a rebuild could expose.

**The static screen of a candidate.**  `mxcc -resource-usage` reports the
registers, the shared memory, the stack frame and the static warp limit of
every kernel a build instantiates.  Those are properties of the code and not
of the device, and they settle the one question the cooperative merge of
session nine left open.  At head dim 128 the merge of four, eight and
sixteen warps uses 2576, 4640 and 8768 bytes of shared memory, and 30 to 46,
24 to 34 and 34 to 36 registers, and **none of them spills a register**.  The
sixteen warp build is worse on both resources for a chain that is only half
as long, which is why it lost by 1.7 % on the device.  The compiler cannot
say whether a CTA of 1024 threads is co-resident, and that question stays
open.

`csrc_native/static_build_ledger.py` turns this into a pipeline: it compiles
a list of candidates and records the source hash, the flags, the compiler
version, the **recipe hash** and the resource table of every kernel.  It
refuses a flag that the build does not know, because a ledger that quietly
measured a different build is worse than no ledger - the first version did
exactly that, and all five of its builds came out with the same recipe hash.

**The identity of a build.**  The shipped `mxmmadecv16_v7b8.so` and a
rebuild from the same source and the same flags have **different hashes and
the same behaviour**: 0.076544 ms flushed, the same 3.05e-05 error, bit for
bit the same output.  A file name is therefore not an identity, and the
routing table named its builds by file name: a deployment that rebuilt the
file would have kept the routing decision and lost the measurement behind
it, silently.  The routing table now carries the hash of the artifact that
was measured next to its file name, and the adapter checks it while the
graph is captured - a host side check, so it is legal during a capture.  A
mismatch falls back to the vendor with the reason
`graph_profile_build_sha_mismatch`.  A table without a hash keeps working.

**The merge on the host.**  `csrc_native/sim_merge.py` models the merge in
float32, in the exact order the kernels use, and answers the three questions
that a new merge family has to answer before it is worth a GPU hour:

* the order the cooperative merge introduced is **more accurate** than the
  order it replaced - 1.5e-07 against 3.0e-07 against a float64 reference -
  because a warp that sums eight splits has a shorter chain than a warp that
  sums sixty four; the whole contribution of the merge to the error of the
  backend is around 1e-07, two orders below the 3.05e-05 that the partial
  results already carry;
* the merged output is a **convex combination** of the partial results, so
  the reduction has a condition number of one and cannot amplify their error:
  the next family is free to restructure the layout and the reduction order;
* the addressing is a bijection over the whole scratch, which is the bug
  class of the last session and which only the device was looking at.

One sharp property fell out of the model: **with as many warps as splits the
cooperative merge degenerates into the v3 merge bit for bit.**

**The next session.**  `scripts/run_ceiling_campaign.sh` runs the whole chain
- the builds, the static screen, the sweep, the table and the end to end run
- in one command, in the order of the cost, so that the next device hour is
spent on measurement and not on preparation.

Evidence: `docs/results/static_ledger.json`,
`docs/results/graph_profile_v10.json`, `docs/results/v7b8_repro.json`.

### Ceiling session twelve (2026-11-28): the cost model of the decode, and the splits the sweep never probed

The fixed cost of a decode was the largest unexplained term left: the fit of
the traffic model said that our fixed cost grows with the batch (about 40 us
at one request, about 300 us at sixty four) while the vendor's does not.
`scripts/decode_cost_model.py` explains it from the same sweeps, with no
device, and it corrects one claim of the previous session in the process.

**The vendor's decode is a line.** Over all 110 measured shapes the vendor
costs `53.08 us + bytes / 1488 GB/s`, with an R2 of 0.99997 and a residual
rms of 5.49 us.  A flat fixed cost and a flat bandwidth, at one request and at
sixty four.

**Our excess over the vendor is the traffic of the split partials.**  The
decode kernel writes, for every (split, batch, kv head, query head), a vector
of `D` floats and four floats of log-sum-exp, and the merge reads them back.
Regressing the excess fixed cost on those bytes gives
`excess = -1.88 us + partial / 657 GB/s`, with an R2 of 0.954 and a t of 48.
The fixed cost that grows with the batch is the round trip of the partials
through DRAM.

**The bandwidth is a function of the number of CTAs and of nothing else.**
One request with 64 splits and eight requests with 8 splits are both 512 CTAs
and measure 1133 and 1162 GB/s; one request with 16 splits and two requests
with 8 splits are both 128 CTAs and measure 393 and 391 GB/s.  The curve
runs from 202 GB/s at 64 CTAs to 1576 GB/s at 32768 CTAs, and the vendor's
1488 GB/s needs about 2048 CTAs.

**The sweep probed the wrong number of splits for a large batch.**  The model
picks the measured number of splits wherever it was measured, and predicts
the time to within two percent.  Where it was not measured, it says that
sixty four requests with a short KV want two splits (a predicted 15.5 %
over the measured best), thirty two requests want two (7.2 %), and sixteen
requests want four (4.3 %).  The sweep stopped at eight.  Measuring those
needs no code: the harness and the adapter already skip the merge when there
is only one split.

**The ask in the other direction needs a merge, and the merge is built.**  At
one request and a long KV the law asks for 128 splits, and the merge of v7
keeps the maxima and the sums of the splits in sixty four shared floats and
gives one split to each lane, so 128 splits would silently drop the rest.
The merge of v8 gives every lane the splits `{lane, lane + 64, ...}` and
stages every split, indexed by the split, in the same shared arrays that
the reduction already reads: the change is the staging loop and the size of
the two arrays, the order of the arithmetic is the order of v7, and at 64
splits the two kernels have the same 4640 bytes of shared memory.  It is
built as `mxmmadecv17`, the decode of the champion compiled from the source
of the champion plus the new merge in a new translation unit and a new
binding, so nothing frozen is touched and the champion stays reproducible.
The static screen says 5152 bytes of shared memory at 128 splits, 6176 at
256, and no register spills.

**The arms do not order the same way everywhere.**  At one request the eight
warp merge of v7 is the champion; at sixty four requests and a short KV it is
not (123.1 us against 100.4 us for the one warp merge of v3).  The routing
table has to name an arm per shape, not per family.

**The model does not regress a wrong answer.**  An arm whose output fails the
quality gate against the vendor is left out of the fit, because a merge that
cannot stage every split returns a wrong result that still has a time.

**The lever of the large batch is worth nothing under the rule of the table.**
The routing table compares an arm with the vendor and scores it over the
whole trajectory of a served request, and under that rule the batched shapes
stay with the vendor: the class b64/gq4 scores -12.71 %, and the ceiling of
a table that could follow the KV length is -6.13 %.  The "+15.5 %" of the
model was against another arm of the same build and never reached the
decision.  The model publishes its own error against the measurement: over
the 112 measured arms it is 2.72 points off on average and 22.4 at the
worst, and it picks the measured arm in 9 of the 14 classes, so it is a
source of probes and not a source of decisions.

**The class key of the table has a price, and it is measured.**  The class is
keyed without the length of the KV cache, because the number of splits is
baked into the captured graph, and the optimum of the number of splits moves
with that length.  A table that re-captures the graph when the KV length
crosses a band does not have that restriction, and with the bands at the
swept KV lengths and only the arms that were measured it scores +11.62 % at
b1/gq4 where the table scores +6.60 %, and +10.06 % at b1/gq8 where the
table scores +5.60 %.  The class key therefore costs 5.02 points and 4.46
points, against the 6.60 % the table already wins: three quarters of the
win, and it is an architecture question and not a kernel question.  The
batches above one gain nothing from it.  Against the 28 % that the attention
operator is of a decode step, five points of the operator are about 1.4 % of
the end to end, which is the size of the win that the table already has.
The request profile of the deployment is a product property: with a clamped
profile the class b2/gq4 becomes a class on the MMA backend at +8.88 % with
no new measurement.

**The device is gone, the measurements are not.**  The C500 instance was
destroyed for want of a renewal, and the local inventory was taken before the
fact was known: the whole working directory of the ceiling session came back
as `artifacts/c500_snapshot_20261128/` (2964 files, 2.68 GB, 227 binaries,
573 result documents), and the sha256 of the five champion binaries matches the
records of the remote byte for byte.  The only binary that did not come back is
`mxmmadecv17_v7b8.so`, built on the remote after the snapshot was taken; its
source and its recipe are local, so a new instance rebuilds it.  The campaign of
the next section had never been run, so no measurement was lost with it.

**The campaign was broken, and the inventory found it.**  The instance was
destroyed, so the campaign script was never run on a machine where nothing
existed yet, and two faults sat in it.  The build helper tested for
`mxmmadecv16$SUFFIX.so` in a variable that was never defined, which under
`set -u` ends the script on the first build.  And the sweep compares against
`mxmmadecv16_nw1.so`, the control arm of the merge of v3, and nothing in the
script ever built it, so the third step of the campaign could not have found
the file.  Both are fixed, and the campaign now also checks the digest of
the four objects against the ones the measurements were taken with,
refuses to measure a build it cannot identify, and checks the device, the
compiler, the model and the room before it spends anything.

**The card does not have to be the 64 GiB one.**  The sweep, which is the
part that costs the hours, peaks at about three gibibytes: the two kibibytes
of the cache at the largest batched shape, a half gibibyte of flush buffer,
the private pool of the graph of the vendor and the partials.  The end to
end run is what wanted the big card, and only because the engine takes eighty
per cent of it: the weights of Qwen3-4B take 7.56 gibibytes and the profiling
of the activations takes about 2.1 more, and the rest becomes the cache of
the keys, which on the 64 gibibyte card held 302400 tokens while one request
of 16384 tokens needs 2250.  A 32 gibibyte card holds about 116000 tokens and a
16 gibibyte card about 22800, so every card of the three runs the whole
campaign, and the size of the cache does not touch the number that is
measured, which is one request.  The campaign now reads the card and sizes the
engine itself.  The laws of the ceiling session are absolute constants of the
card they were measured on, so the campaign probes the bandwidth of the new
card first and says whether it is the same die.

**The instance and the repository had drifted, and the digest found it.**  The
instance was destroyed, and the inventory of what came back turned up a copy
of the decode kernel whose digest is not the digest of the file the
repository holds.  The two differ in the code that the group limit compiles
in, so the recipe ids of the published static ledger cannot be produced from
the repository - but the binaries did not move, because the group limit is
compiled out when the limit is zero, and the three objects that carry the
measurements rebuild byte for byte.  The guard of the adapter compares the
digest of the shared object and not the recipe id, so no published number is
wrong and no run is affected.

**And the object with the group limit was never what its name says.**  The
object `mxmmadecv16_v7b8g256.so` of the old instance is the build of the
source *without* the group limit, under the name of the build with it:
rebuilding it from that source reproduces its digest byte for byte, and the
two objects differ by forty bytes, which is the module name that is compiled
in.  The adaptive behaviour was designed and committed, and was never
compiled into an object that was measured.  The campaign now gates only the
objects that carry a measurement, and puts the object with the group limit
into the batched sweep as a third arm, so the fallback is measured for the
first time.

**A new instance, without a card, reproduces the champion byte for byte.**
The compiler of the platform finds no device and uses its default
architecture, and that architecture is the architecture of the card: the
control arm, the champion and the merge above sixty four splits all rebuild
to the digests the measurements were taken with, on a machine that has no
card in it.  The campaign can therefore prove the identity of what it is
about to measure before it spends a GPU hour on it.

`scripts/run_ceiling_campaign.sh` now runs the batched sweep with the number
of splits that was never probed, the sweep with the counts above sixty four,
and the model over both sweeps, so the campaign produces the next list of
probes and not only numbers.

Evidence: `docs/results/decode_cost_model.json`,
`docs/results/decode_traffic_model.json`, `docs/results/static_ledger_v8.json`.
The session handover of that run is an internal document and stays local under
the release layout.

### Ceiling session thirteen (2026-11-30): the end to end run, and the arm the table named

**The laws hold on the new die.**  A new C500 instance was rented, the three
laws were re-measured on it and they came back to within 0.1 percent: the
bandwidth probe reads 1611.2, 1437.4 and 1517.5 GB/s against the 1611.4,
1436.4 and 1516.2 GB/s of the card before the restart.  The question of more
than 64 splits is answered by measurement: over the shapes of the served
request 64 splits wins everywhere, and neither 128 nor 256 splits ever wins.

**The end to end run of the first campaign lost by 1.6 percent, and the
sweep says why.**  At the KV length of the served request (8192 tokens) the
32 split arm of the champion is 5.31 percent slower than the vendor and the
64 split arm is 6.87 percent faster.  The table named 32 splits because the
lifetime rule scored the arms over request profiles that stop at a KV length
of 5120, and the profile of the request that was actually served was not
among them.

**The comparison was biased by design as well.**  The campaign ran the
vendor first in every round, and the vendor was 3.5 percent slower on its
first run than on the two that followed it.  `scripts/run_e2e_ab.py` now
rotates the arms, so that with three arms and three rounds every arm sits
in every position exactly once.

**The balanced comparison wins every round with the right arm.**  The
vendor measures 100.345, 102.408 and 100.525 tok/s; the table with 32
splits measures 100.000, 100.005 and 99.726; the table with 64 splits
measures 103.814, 104.061 and 103.368.  The 64 split table is +3.45, +1.61
and +2.83 percent over the vendor of the same round and +2.63 percent over
the mean of the vendor, and the 32 split table loses every round.  One
number in the table, and it is the number the sweep measured.

**A routing table is a claim about a KV range.**  The number of splits is
baked into a captured graph, and the graph serves any KV length up to the
extent it was captured at.  The builder now publishes the range over which
the chosen arm is not slower than the vendor (`max_kv_len`), and the capture
refuses a graph that can serve past the range of the table
(`graph_profile_kv_extent_beyond_the_table`) and falls back to the vendor.
On the device, at a context of 8192 tokens, the 32 split table is refused
because its range ends at 6144 and the 64 split table is served because its
range ends at 12288; the dispatch log of the refused arm has no
`mma_split_decode` event in it at all.

At a context of 8192 tokens the three arms measure 99.640, 100.050 and
101.848 tok/s for the vendor, 98.862, 100.769 and 100.957 for the refused
table and 104.055, 103.090 and 104.153 for the served one: **+4.00 percent
over the median of the vendor and +3.24 percent over its mean**, and
+4.43, +3.04 and +2.26 percent round by round.  The refused arm has no
`mma_split_decode` event in any of its three rounds and the served arm has
36 of them in every round.

**The end to end gain is a function of the context length.**  The same two
arms at three contexts measure 113.671 against 114.982 tok/s at 1536
tokens of context, 107.177 against 110.886 at 4096 and 100.513 against
103.766 at 8192: **+1.15, +3.46 and +3.24 percent**.  The operator gain
shrinks with the context (+18.67 percent at 1536, +6.87 percent at 8192)
but the end to end gain does not, because the attention operator is a
growing share of a decode step.  The path pays off from about four
thousand tokens of context on.

**The model had to be fixed to say any of this.**  The fit of the fixed
cost is a quadratic in the number of splits, and past the point where it
turns over it predicts a negative time: the model published -2672 us and a
gain of 3841 percent at 256 splits, and a class ceiling of +441 percent
where the measurement says a loss of between 7 and 14 percent.  The model
now says which number of splits it is allowed to talk about, and every
caller goes through that range.

**Two more defects of the same kind.**  The campaign's model step lost the
profiles of the served request, so the class trajectories were empty and
the KV segmented table was never computed.  And two sweeps of the same
shape replaced each other instead of merging their arms, so the 64 splits
of the champion were never seen next to the 128 and 256 splits of the new
build.

**What the reproducibility comparison says.**  Over the 234 arms of the
same shapes on the two cards the drift has a median of -0.53 percent.  Our
own 208 arms drift by a median of -0.52 percent and at most +0.43 percent;
the 26 arms of the vendor drift by a median of -0.81 percent and at most
+12.43 percent, and six of them drift by more than 2 percent.  The
uncertainty of the comparison against the vendor is mostly the uncertainty
of the vendor.

Evidence: `docs/results/route_table_session12.json`,
`docs/results/route_table_batched_session12.json`,
`docs/results/route_table_ns256_session12.json`,
`docs/results/route_table_repro_session12.json`,
`docs/results/decode_cost_model_session12.json`,
`docs/results/graph_profile_session12.json`,
`docs/results/graph_profile_session12_s32.json`,
`docs/results/graph_profile_session12_s64.json`,
`docs/results/session12_vendor_*.json`, `docs/results/session12_table_*.json`.

### Ceiling session fourteen (2026-11-30): the mechanism of the end to end gain, and a gate with one end only

- **机制查清了**：端到端增益 **≡ 注意力算子的时间差**，没有别的暗收益。四个上下文上
  端到端结果的符号都跟着算子级走，两端量级也接近：8192 → +3.24%（算子 +6.87%）、
  12288 → +0.19%（+1.66%）、16384 → **−0.93%**（−0.74%）、128 → **−1.24%**（−5.29%）。
  8192 处算子省 5.63 µs/层 × 36 层 = 203 µs/token，实测省 323 µs/token（引擎里还有
  1.2× 的分页惩罚）；128 处注意力几乎不做事，增益就是 0 甚至为负——这排除了
  "每层每步省了固定开销"这个假说。
- **修掉的闸门漏洞**：路由表的 `kv_range` 有上下两端，运行时**只查了上界**。表声明
  512..12288，而整窗只有 256 的引擎照样走了 MMA（表自己写着该处 −5.29%）。现在下界
  也查：整个上下文窗口都在表的区间之下 → 回落厂商。提交 `c9cc413`，测试 10 条全过。
- **天花板还剩多少**：用上一轮的空注意力实验估，解码步 9960 µs 里，模型权重前向
  7982 µs 是压不住的地板，注意力约 1978 µs（19.9%）。8192 上下文按 1611 GB/s 峰值算，
  注意力侧理论下界是 750 µs → **还剩约 +14% e2e**，现在吃到 +3.24%。
- **新增 `scripts/trace_e2e_worker.py`**：用 torch.profiler 追真实 vLLM 解码步的设备
  kernel（引擎单进程，profiler 才看得见 worker），用来测"注意力占解码步多少"和
  "算子那 45 µs/层的固定成本从哪来"。远端脚本已上传（`session18_trace.sh`），
  明天开机后跑。
- **实例已关机**：`jiajia-mxc500-0005`（模力方舟按量计费）已在控制台关机，磁盘保留
  36 小时，本地证据全部取回。

### Ceiling session fifteen (2026-11-30): the trace of a decode step, and the price of the split combine

- **追踪打通了**：新增 `scripts/trace_e2e_worker.py`（引擎单进程 + torch.profiler，
  追真实 vLLM 解码步的设备 kernel），`scripts/analyze_trace.py` 改成**设备 kernel 与
  主机事件分开统计**（原来把 `mcEventSynchronize` 算进去，占比 89% 是噪音）并给出
  每调用 µs。两臂各 2268 次调用 = 63 步 × 36 层。
- **每层每步的注意力拆开了**：
  - 厂商：`flash_fwd_splitkv` **39.49 µs** + `flash_fwd_splitkv_combine` **21.23 µs** = **60.72 µs**
  - 我们：`mma_decode_kernel` **40.55 µs** + `mma_combine_v7` **7.80 µs** = **48.35 µs**
  - **我们省下的 12.37 µs 全部来自归并 kernel（快 2.7 倍）；主 kernel 其实比厂商慢 1.06 µs。**
- **厂商的归并 kernel 是纯开销**：搬约 1 MB 却要 21.23 µs（roofline 只要 0.7 µs），
  每 token 烧掉 764 µs = **解码步的 7.8%**。
- **地板在新实例复现**：空注意力 125.745 tok/s → **7952.6 µs/token**（旧实例 7982 µs，
  一致）。于是解码步 = 7953 µs 权重前向 + 1997 µs 注意力（**20.1%**）。
- **天花板两个独立算法一致**：地板 + roofline（1.203 GB/token ÷ 1611 GB/s = 747 µs）
  → 步长 8700 µs = 114.9 tok/s = **比厂商 +14.4%、比我们现在的表 +10.8%**；
  追踪法（60.72 µs/层 vs roofline 20.8 µs/层）也是 +14%。
- **sweep 的"固定成本 45 µs/层"是假的**：追踪说我们整个 kernel 只要 40.55 µs，
  其中读 KV 29.8 µs → **真实每次调用成本约 10.7 µs**，另外 35 µs 是 harness
  （图回放 + 刷 L2）。模型对臂的排序没错，但固定成本虚高约 4 倍。
- **下一块天花板**：我们的读 KV 速率 1123 GB/s **低于厂商的 1331 GB/s**——因为我们的
  grid 是 batch×kv_heads×splits，batch 1 / 64 splits 只有 512 CTA（该规模机器上限
  1150 GB/s）；厂商在同样 KV 下 CTA 更多。**但加 splits 不划算**：8192 上 s64 76.54、
  s128 81.92、s256 97.79 µs（厂商 83.20）——读快的那部分被涨得更快的归并吃掉。
  所以真正的杠杆是**把归并融掉**（单 kernel / 融合 split），这样才敢用更多 CTA。

### Ceiling session sixteen and seventeen (2026-11-30): the count was chosen on four values, and the output was copied for nothing

- **split 数是在四值网格上选的**。老扫描只看 8/16/32/64，但 grid = batch×kv_heads×splits，
  b1/8 heads/64 splits = 512 CTA，在 104 SM 上是 4.9 CTA/SM，**不是整数波**；
  落在整数波上的 count 不必是 2 的幂。session23 全扫 v17 build：**13 个 KV 长度
  （128…32768）× 2 个 group 数 × 25 个 count（8…256）**，v16 build 作对照，
  **质量闸门 1e-3：384 个臂 0 失败**。
- **gq4 在每个 KV 长度上都赢**，最优 count 随 KV 增长（128→s8、4096→s52、
  **8192→s88**、32768→s92）；KV8192 对厂商 **-12.65%**（旧表 s64 只有 -6.87%）。
  **gq8 也全长度赢**（8192 最优 s52，-14.24%）→ **gq8 整类从 vendor 翻成 MMA**。
- **三张新表**（`docs/results/graph_profile_session23{,_long,_served}.json`）：
  混合画像 → s52，长上下文画像 → s88，单一工作负载 → s88。**一个 count 是与部署
  画像绑定的妥协**，不是全局最优。
- **追踪挖出每层每步一次的 8 KB output 拷贝**：`Memcpy DtoD 8192 bytes = 11.84 µs`，
  2267 次 = 26.8 ms = 设备忙时的 4.5%。8 KB 的带宽时间只要 5 ns，**成本全在这次
  小拷贝的固定开销（约 10 µs）**。原因是 kernel 写自己的 buffer 再拷回调用方。
  → **kernel 现在直接写调用方的 output buffer**（`MXFA_MMA_DIRECT_OUT`，默认开；
  地址不匹配时仍回退拷贝）。厂商 FA2 无 `out=` 接口，**厂商那份拷贝消不掉，比较仍公平**。
- **端到端（3 臂 × 3 轮，平衡轮换）**：vendor 100.20 tok/s；旧表 s64 **+7.03%**；
  新表 s88 **+8.55%**。上一轮（旧代码）vendor 100.246 → s64 +3.790%、
  s52 +4.860%。**厂商臂两轮只差 0.05%（仪器噪声）**，所以 **+3.79% → +7.03% 就是
  那份拷贝（+3.24 个点）**，s88 再 +1.52 个点。
- **s88 在位追踪**：decode **35.58 µs** + 归并 **8.16 µs** = **43.74 µs/层**（旧代码
  40.55+7.80+11.84 = 60.19 µs，**-27.3%**）；全程 DtoD 拷贝 2304 次/27.5 ms →
  **36 次/0.71 ms**；设备 kernel 总时长 662 ms → **563 ms**。
- **天花板口径修正**：roofline +14.4% **被证伪**——我们读 KV 35.58 µs vs 厂商 39.49 µs，
  **同一堵墙**；session25 证明**页散列不是原因**（顺序 71.7 µs vs 散列 71.9 µs，
  厂商两轮却差 7% = 仪器噪声）。所以注意力天花板 ≈ **+11%**，当前 **+8.55%**，
  剩下的基本就是归并（占我们每层注意力的 18.7%）。
- **归并的新发现（session26 在跑）**：trace 里归并 kernel 名为
  `mma_combine_v8_kernel<0, 8, 128>`——**那个 0 代表走了运行时循环**：v8 merge 只为
  2 的幂实例化静态模板，而细扫出的最优 count 是 **52/88/92，一个都不是 2 的幂**，
  **表选出来的 count 恰好落进归并最慢的路径**。新增 `csrc_native/mma_combine_v9.cpp`
  （不改冻结源）：① 每个 count 都有静态模板；② **按 head 维分块**，grid 从 32 变成
  32×DIM_BLOCKS（"对 splits 求和"不耦合维度），数值与 v8 逐位一致。
  session26 用 d1（= v8 + 静态模板，控制组）/ d2 / d4 / w16 五个臂同轮交织对比，
  **把"模板"和"按维分块"两项分开归因**。
- **v9 归并的两条轴都被测量否掉（负向）**：质量全过（2e-05~3e-05，闸门 1e-3），
  但 **d1（只加静态模板）与 v17 持平（-0.35% / +0.6%）→ count 不是归并付的代价**；
  **d2/d4（按维分块增 CTA）慢 1.8%~17% → 归并不受"组数"约束**；w16 慢 3.9%。
  → **归并不是算术成本，是启动成本**（主文档 4.2 节早有此结论）：融进 decode 已在
  v15 被否（归并失去并行度），而归并后面紧跟着消费它结果的投影，**没有东西可以
  与它重叠**。归并这条路关闭。
- **解码的 warp 数在细扫出来的 count 上重测（session28，负向）**：三 build × 8 个
  count × 4 个 case，同轮交织。**一 warp/CTA（冠军）配 s88 在四个 case 全部最优**
  （8192/gq4：-13.3%）；**两 warp/CTA 最好只有 -6.2%**（它的最优点在 s24，因为
  2 warp 的 CTA 用一半 CTA 覆盖同样 key），**四 warp/CTA 直接输 10.8%**。
  机制：**2 warp 的 CTA 占双倍 shared memory，卡每 AP 只有 64 KiB → 一波里只剩
  6 warp/AP（冠军 7）**。解码的配置到顶了。
- **swizzle 布局在单请求下重测（session29/30，正向命中）**：冠军每 AP 只能放 7 个
  CTA（shared stride 128 把 K fragment 读全压在一个 bank 上），所以一波是 728 CTA、
  正好被 88 这个 count 填满，**104 个 count（832 CTA）要落进第二波，是全扫描里
  最差的一个**。`MXFA_SWIZZLE=1`（只改一个开关，冻结源不动，CTA 的 shared 从
  9216 降到 8192）把每 AP 的 CTA 数抬到 8 → 一波 832 CTA → **最优 count 变成 104**：

  | case | 冠军最佳 | swizzle 最佳 | 对厂商 |
  | --- | --- | --- | --- |
  | 8192 / gq4 | s88 0.0719 ms | **s104 0.0701 ms** | -13.0% → **-15.2%** |
  | 12288 / gq4 | s88 0.0840 ms | **s96 0.0817 ms** | -9.9% → **-12.4%** |
  | 8192 / gq8 | s52 0.0755 ms | **s52 0.0737 ms** | -10.1% → **-12.2%** |
  | 12288 / gq8 | s88 0.0876 ms | **s88 0.0860 ms** | -8.1% → **-9.7%** |

  **count 的悬崖没了**：swizzle 在 88..112 是一段平台，而冠军在 104 是断崖。
  table 的 count 因此更稳（表里那个"最优点"不再是一根针）。swizzle + 2 warp/CTA
  则慢 11% → **布局和 warp 都吃那 64 KiB 的 shared memory，只能要一个**。
- **新表（swizzle build）**：session30 把 swz build 在 13 个 KV 长度 × 2 个 group
  数上全扫，session32 用与长上下文表**完全相同**的配方（lifetime 规则 + 4 个画像）
  建表：**b1 gq4 → swz@52，最坏 +13.89%**（旧表 v17@88 最坏 +10.47%），
  **类的 KV 覆盖从 512 扩到 128**（短上下文也够格进 MMA）；b1 gq8 → swz@52，
  最坏 +10.78%。另有"单一工作负载"表（只有 8128:64 一个画像）→ swz@104，
  在 8192 上 -15.2%。

### Rejected by measurement

These directions were implemented, measured and dropped. The negative results
are kept because they bound the remaining search space.

| Direction | Result | Decision |
| --- | --- | --- |
| The swizzled 128-column shared layout: eight CTAs per PEU without the bank conflict (`MXFA_SWIZZLE`, v16) | 1437.6 GB/s at split 8 (+0.95 %) and 1426.9 at split 12 (-0.4 %) against the champion's 1432.8; correct to 3.05e-05 | Rejected: the extra resident warp is worth about one per cent, and the padding of the stride and the seventh CTA are the same decision |
| The cooperative merge with two warps (`MXFA_COMBINE_V7_WARPS=2`) | 81.7 us against 75.8 us for eight warps and 82.4 us for the vendor, at the production shape | Rejected: the chain of a warp is still 32 loads long |
| The cooperative merge in the serving regime | 1632.5 us against 1595.4 us for the v3 merge at batch 64 | Rejected for that regime; the kernel falls back to v3 above `MXFA_COMBINE_V7_MAX_GROUPS` |
| The first v7 builds, without the champion's warp barrier | the decode 74.2 us against 68.6 us for the champion | Rejected: the builds did not carry `MXFA_WARP_BARRIER`; the control with the merge switched off was exactly as slow |
| The 32 lane butterfly in the maximum reduction of the merge | an error of 1.2e-3 against the vendor | Rejected: the warp of this kernel is 64 lanes wide, so the butterfly starts at 32 |
| The output write of the one warp variant of the merge | 2048 of 4096 elements were never written | Rejected: a CTA of one warp has 64 threads and the head dimension is 128 |
| Sixteen warps of a CTA in the cooperative merge (`MXFA_COMBINE_V7_WARPS=16`) | 0.0778 ms against 0.0765 ms for eight warps at the production shape, -7.32 % against the vendor where eight warps are -8.84 % | Rejected: the warp count of the cooperative merge has an optimum at eight. Below it the chain is too long, above it the cross warp reduction and the shared memory traffic cost more than the shorter chain saves |
| The first sweep of the intermediate KV lengths | the vendor baseline of the 12288 key shape was 0.1075 ms against 0.0975 ms in the unified sweep, 10.3 % apart, while the other eleven lengths agreed within 3 % | Discarded: the whole grid was re-measured in one single run of fifteen rounds, and the table is built only from that run |
| The V fragment read widened to one 8-byte load per dim tile (probe, v16) | 1441.6 against 1433.3 GB/s, +0.6 % | Rejected: the narrow reads are not the cost, their latency is - and this probe is the ceiling of every widening route |
| The Q fragments re-read per dim tile instead of kept in registers, re-tested on the champion build | 1253.3 against 1432.5 GB/s, -12.5 % | Rejected, the Q fragments have to stay in registers |
| The shared-memory throttle: seven resident warps is the plateau | five CTAs -9.4 %, four CTAs -19.4 %, eight CTAs at best +0.95 % | Measured, not a direction: the shared footprint is not what the kernel is short of |
| Reading the split partials in chunks of sixteen (`MXFA_COMBINE_V4`) | Bit for bit the same merged value (524288 elements, difference 0.0), and 1359.6 versus 1368.2 GB/s at split 12 | Rejected on speed. The merge is not waiting for the partials, so the load-latency direction is closed |
| Scalar page ids in two registers instead of the per-element page lookup | 5.9% slower on hd128, 13.4% slower on hd64; costs 6 vector registers and one warp of occupancy | Rejected, off by default, kept in the source as the negative record |
| 64-bit shared-memory fragment load instead of four 16-bit loads (`v5`) | 7.5% / 10.2% slower than the same build without it | Rejected, kept as the negative record |
| `cp.async` / `bsm128` staging, two-stage and single-stage (`v3`) | 0.693x / 0.499x and 1.156x / 1.010x, with non-finite output in 93/192 and 96/192 quality checks | Rejected on correctness and on speed |
| V transpose in shared memory | Median slowdown 53.96% (NWARP=3), 60.61% (NWARP=4) | Rejected, disabled in the candidate build |
| Q-buffer reuse in the K shared-memory region | Median -0.05% versus W4, no stable gain | Rejected, not integrated |
| Removing shared-memory stride padding | Median -17.28% versus W4, slower in 16 of 16 cases | Rejected, not integrated |
| Q reuse combined with unpadded stride | Median -17.26% versus W4, slower in 16 of 16 cases | Rejected, not integrated |
| Warp count W1 | Median -36.44% versus W4 | Stopped |
| Warp count W2 | Median +1.85% versus W4, with large regressions on long-KV batch-one cases | Stopped |
| Warp count W3 | Median +11.09% versus W4, faster in 10 of 16 cases, but slower than vendor in 16 of 16 | Kept as the only follow-up candidate |
| Bulk shared-memory copy (`bsm`) as the staging path of the MMA kernel (`v7`) | 559 GB/s at best, 30% slower than the register staging of the same tile; two tiles in flight is worse than one | Rejected on speed, kept as the negative record |
| Unpadded tile with an XOR-swizzled unit index (`v7`) | 704.3 GB/s versus 798.1 GB/s for the padded layout of v4, 12% slower | Rejected on speed, kept as the negative record |
| 8-byte bulk-copy unit | One instruction still writes 1024 bytes but carries only 512 bytes of data, so the shared-memory footprint doubles | Rejected, the 16-byte unit is kept |
| Two tiles in flight in the register file (`MXFA_V4_PREFETCH_DEPTH=2`) | 649.9 versus 664.7 GB/s, which also refutes "bandwidth scales linearly with the bytes in flight per thread" | Rejected, kept as the negative record |
| One accumulator per dim tile for the QK product, plus hoisted MMA fragments (`v8`) | 762.1 GB/s versus 797.5 GB/s for the same kernel with the serial accumulator chain; 769.7 GB/s for the accumulator change alone | Rejected, kept as the negative record. The `mctlass` `accum[m][n]` pattern does not help here, and the v8 build with both switches off reproduces v4 to 0.6 GB/s |
| 8-byte staging loads at NWARP = 1 | 627.0 GB/s versus 856.5 GB/s for the 16-byte staging load | Rejected, the 16-byte staging load is kept |
| Compressing the CTA to the vendor's 8192 bytes (unpadded tiles, 8 CTAs per PEU) | 857.0 GB/s versus 856.5 GB/s for the 9216-byte CTA | No effect. Together with the occupancy probe this closes the occupancy direction |
| Fusing the split merge into the decode kernel (`MXFA_FUSED_MERGE`) | Correct (error against the vendor unchanged at 3.05e-05) but 1085.8 versus 1368.4 GB/s at split 12; no register spill (210 versus 212 MTregisters, zero stack frame) | Rejected on speed. The merge loses its parallelism: 4096 warps in the separate kernel become 512 CTAs that each merge eight groups |
| The split merge specialised for 32 and 64 splits (`MXFA_COMBINE_V3_WIDE`, v16) | 0.0837 ms against 0.0809 ms for the generic template at the production shape (batch 1, 32 splits, 8192 keys) | Rejected: the unrolled 32 iteration loop costs more than the runtime integer divisions it saves |
| The page id clamp that makes the kernel survive a CUDA graph capture (`MXFA_CLAMP_PAGE`, v16) | Numerically free (3.05e-05 against the vendor) but +34 % at batch 64 and +27 % at batch 1; the branchless form is no better | Rejected on speed, kept as the record of what a capture costs |
| Two tiles in flight, re-measured in the single request regime (`MXFA_V4_PREFETCH_DEPTH=2`, v16) | 0.0922 vs 0.0878 ms at 32 splits | Rejected, 5 % slower: the second staging set costs registers, and that regime is short of warps, not of loads |
| The chunked merge, re-measured in the single request regime (`MXFA_COMBINE_V5`, v16) | 0.0927 vs 0.0878 ms at 32 splits | Rejected, 5.5 % slower: 170 registers at 64 splits leave two resident warps per PEU |
| The merge block shape as a variable (`MXFA_COMBINE_WARPS`, v16) | 0.0804 vs 0.0814 ms at 64 splits | No effect: the merge is bound by the number of groups, not by the shape of the block |
| Three and four warps per CTA in the single request regime | 0.0980 and 0.1060 ms against 0.0893 ms for the vendor | Rejected |
| Eight warps per CTA | 73728 bytes of shared memory against the 65536 the device offers | Does not fit |

Reducing shared memory did not by itself admit a second block per multiprocessor,
and a higher occupancy reading did not predict better latency.

### Not established

- **The per-shape dispatch profile has not been regenerated, and this release
  does not ship it.** It still carries the previous sweep set, and the recorded
  shared-object digests no longer match any current build, so which variant
  produced each profile point cannot be re-derived from the digests alone.
  The ceiling sweep and the profile refresh are still open work; the numbers
  quoted here are the ones measured in this session, with the build flag they
  were measured with.  The artifact this release ships is the shape-level
  routing table of the "Release materials" section: it was measured in
  session 41, and the digest of the binary it was measured against is bound
  into it.
- **The remaining 1.60x gap to the vendor is not fully explained.** The time
  budget shows that 82 % of the kernel is the memory path and only 18 % is the
  matrix arithmetic; a probe with the kernel's own addressing and its own
  occupancy reaches 1595-2100 GB/s, so neither the addressing nor the occupancy
  is the limit. The barest evidence is that the MMA time and the memory time
  are **additive rather than overlapped**: removing the QK MMAs and removing
  the PV MMAs separately saves more together than removing both at once. The
  single-buffer staging makes `STS(tile n+1)` wait for `MMA(tile n)` to finish
  reading the same buffer, and the two are separated by a barrier. The next
  direction to test is therefore making the arithmetic and the memory movement
  overlap, not reducing the shared-memory footprint further. The vendor's
  device code could not be disassembled (the instance has no `cuobjdump` or
  `nvdisasm`), so its tile layout, fragment width and pipeline depth remain
  unverified; only its host-side launch configuration was recovered.
- No general parity with the vendor tensor-core path. Long-KV and large-batch
  shapes remain materially slower than vendor; the worst per-shape best-split
  result in the three-way audit was `-238.26%`.
- No end-to-end TTFT, prefill or latency improvement is claimed.  The end to
  end decode throughput of +9.47 % is a claim of this release, and it holds for
  a single request at a batch of one (see "Release highlights"); it is not a
  claim about TTFT, prefill, long context or larger batches.
- No model-level quality or performance improvement is claimed.
- **The per-shape dispatch profile is not wired into the runtime.** The
  profile and the policy agree on every measured shape and the policy is
  fail-closed, but no shape has entered a production dispatch path.  The
  shape-level routing table is wired: the session 41 request records 36
  `graph_profile_class_match` selections and dispatches `mma_split_decode`
  for them.
- The **head_dim 64 mechanism of the scalar-page regression is not explained**.
  The register count drops by the same order as on head_dim 128, but the
  occupancy estimate does not change there, so the 13.4% difference is still
  unexplained; the dependency-structure hypothesis has not been measured.
- The **ORACLE ceiling is the optimistic bound.** 9 of the 81 eligible shapes
  win only against the vendor latency of their own sweep; against the median
  vendor latency the reachable set is 72/140.
- GQ=7, prefill, CUDA Graph capture and vLLM versions beyond the recorded
  ones remain outside the support claim.  BF16 is measured on the ceiling axis
  only - the weight GEMV - while the performance numbers of this release are
  measured in FP16.

### Documentation

- [`V1_6_CEILING_PROBE_20261126.md`](docs/V1_6_CEILING_PROBE_20261126.md)
- [`V1_6_PHASE_RESULTS_ZH_20261126.md`](docs/V1_6_PHASE_RESULTS_ZH_20261126.md)
- [`V1_6_PHASE0_BASELINE_AUDIT_20261031.md`](docs/V1_6_PHASE0_BASELINE_AUDIT_20261031.md)
- [`V1_6_PHASE1_LAYOUT_WARP_AUDIT_20261101.md`](docs/V1_6_PHASE1_LAYOUT_WARP_AUDIT_20261101.md)
- [`V1_6_C500_VALIDATION_20261031.md`](docs/V1_6_C500_VALIDATION_20261031.md)
- [`V1_6_C500_SESSION_PLAN_20261109.md`](docs/V1_6_C500_SESSION_PLAN_20261109.md)
- [`V1_6_DEVELOPMENT_GATES.md`](docs/V1_6_DEVELOPMENT_GATES.md)

## v1.5.0 (2026-10-24) - observable C500 decode and exact-profile MMA

v1.5.0 connects the project's M1 and MMA Split-KV decode work to real C500
vLLM workers, makes candidate execution auditable, and publishes the measured
performance boundary against both project v7 and MetaX vendor.

### Release highlights

- Added the C500 MMA Split-KV decode path for FP16 single-token decode. Device
  probes recovered the fragment mapping used by
  `__builtin_mxc_mma_16x16x16f16`, and runtime selection is restricted to
  exact calibrated shapes.
- Fixed a nondeterministic Split-KV scratch corruption. Invalid query lanes
  used `lane < 16` instead of `lane < GQ`, wrote into the next slot, and raced
  with its legitimate writer. The corrected path validates all 8/8 split
  slots and reduces combined-output max error from `2.99e-2` to `6.81e-5`
  against the FP32 reference.
- Added exact-profile guards for batch, KV length, dtype, head dimension, GQA,
  KV heads, page size, MMA binary variant, and shared-object identity.
  Unprofiled or mismatched requests return to MetaX vendor.
- Added cross-process vLLM backend registration through
  `vllm.general_plugins`, with explicit verification that EngineCore resolves
  `MXFlashAttnImpl`.
- Verified real worker dispatch on C500 with vLLM 0.17.0 and 0.28.0. Dispatch
  records distinguish M1, MMA, vendor prefill, direct vendor execution, and
  fallback.
- Published sanitized result data, reproducible README charts, an evidence
  index, technical highlights, and a release-validation report.

### Measured release boundary

- On four vLLM 0.17.0 Qwen3-4B/8B long-decode workloads, M1 delivered
  `2.67-3.54x` project-v7 throughput and reached `79.2%-86.5%` of MetaX
  vendor throughput. Project v7 is an in-house historical baseline.
- On one exact Qwen3-4B operator shape
  (`batch=1, KV=128, 32 Q heads, 8 KV heads, GQA=4, head_dim=128,
  page_size=16, split=4`), MMA median latency was `43.520 us` versus
  `46.592 us` for vendor over 100 rounds, about 6.6% lower at that shape.
  This is not an end-to-end speedup claim.
- Prefill remains on the MetaX vendor production path. Backward uses an
  explicit MetaX provider and is not an in-house kernel. BF16 MMA, FP8,
  multi-card execution, SGLang, and GQ=7 remain outside the release claim.

### Fixed

- The attention backend is now delivered to the process that actually
  resolves it.  `AsyncLLMEngine` spawns the EngineCore as a separate
  interpreter; a registration performed inside a function body (or inside a
  script's `__main__` guard) was never re-executed there, so the worker kept
  the MetaX vendor implementation while the harness still reported
  `registered=true`.  The plugin is now published through the
  `vllm.general_plugins` entry point, which vLLM loads in every process it
  creates.
- `register_vllm_v1_backend()` reports every step separately and only claims
  `registered=true` when all of them succeeded.  The MetaX compatibility layer
  no longer swallows failures, and the function self-checks that
  `get_impl_cls` resolves to `MXFlashAttnImpl`.

### Added

- `integrations/vllm/plugin.py` and the `vllm.general_plugins` entry point in
  `pyproject.toml`.
- `tests/test_vllm_backend_selection.py` - 14 CPU-only cases that rebuild the
  vLLM v0.17 registry and the MetaX platform selector faithfully and assert
  the resolved implementation class.  No GPU, no vLLM install, no network.

### Changed

- vLLM 0.28 is classified as supported; the streaming harness uses
  `AsyncLLM` when it exists and keeps a baseline run on the vendor path.
- The C500 launchers export `PYTHONPATH` so that an uninstalled checkout still
  reaches the spawned worker through `sitecustomize`.

### GQA sweep: where the self written kernel stands

- A kernel level paired sweep over GQ in {1, 2, 4, 8} (vendor against the best
  M1 split count, nine interleaved randomised rounds, random physical page
  mapping) shows M1 behind the vendor everywhere, from 1.7x at GQ=1 to 8.8x at
  GQ=8.
- The reason is structural and now measured: the vendor's time falls sharply as
  the GQA group grows - its kBlockM = 16 tile amortises one K tile read over
  several query heads - while M1's time barely moves, because a scalar path
  does not care how the group is sized.  The gap is therefore a monotone
  function of the GQA group size.
- The hypothesis that MHA or MQA would be a niche for M1 is refuted: even at
  GQ=1, where the tensor core is least efficient, the vendor stays 1.7x to
  2.6x ahead.
- Extending the contract to GQ=1 does work numerically (max absolute error
  6.1e-5 to 1.2e-4).  MXFA_GQ_EXTRA adds it behind a compile time switch that
  defaults to the shipped contract {2,4,8}.  Note that the guard exists twice,
  in the split entry and in the direct entry, and both have to move together.
- Incidental finding: with VLLM_ATTENTION_BACKEND set to FLASHINFER or
  TRITON_ATTN, the M1 split kernel is not dispatched at all - the events show
  native_decode instead of m1_split_decode.  Only the FLASH_ATTN backend
  engages it.  That coupling still needs to be located.

### The kernel gap is an algorithm gap, not an instruction choice

- The MetaX vendor kernel computes QK^T with tensor cores: the xcore1000
  split kernel in MetaX-MACA/flashattn has 82 MMA references and **zero**
  cross lane reductions.  M1 computes it with scalar FMAs and **4231**
  llvm.mxc.mov.shfl.i32.  That is the 3.2x to 7.43x kernel level gap.
- This supersedes two earlier plans.  Switching the softmax rescale to the
  hardware expadd is worth 0.5% to 1.5% end to end, because the exponent is
  not on the critical path.  And the fast mov_shfl primitive has only three
  mode families (broadcast from a fixed lane, up, down) with no XOR permute,
  so a butterfly reduction cannot be expressed; the BSM xor is slower anyway.
- What remains for the kernel is either an MMA rewrite of QK^T - packing the
  GQ query heads of one KV head into the MMA M dimension, the way
  FlashAttention-2 does for decode - or accepting that the kernel is not the
  contribution and that the integration layer is.
- See docs/V1_5_KERNEL_GAP_ROOTCAUSE.md.

### Exponent path: measured, and the roadmap corrected

- Decoded what the hardware instruction actually is: llvm.mxc.expadd.f32.i32(X, Y)
  computes 2^X * 2^Y, and the compiler uses it for exp(a - b) and for overflow
  protection.  v7 gets it because it writes __expf(sc[s] - m); M1's hand written
  polynomial never can.
- An isolated probe of nine exponent implementations shows the polynomial
  MXFlashAttn has been using is the slowest of them all: 2436 ns per dependent
  exponent against 1084 ns for __builtin_exp2f.  The original conclusion
  ("exp2f is a libdevice call that breaks the pipeline") was about exp2f, which
  is a different function from __builtin_exp2f.
- End to end the change is worth 0.5% to 1.5% only, because M1's exponents are
  independent of each other and their latency is hidden by ILP.  The exponent is
  not on the critical path.
- The change is kept anyway: slightly faster, more accurate (1 ulp instead of a
  1.5e-6 truncation) and 993 fewer llvm.floor.f32 in the IR.  MXFA_EXP_MODE
  selects the implementation, with the historical polynomial still available.
- Consequence for the plan: the cross lane reduction is the real critical path
  (4231 llvm.mxc.mov.shfl.i32 against 0 in v7), not the exponent.  The Gate 4
  note proposing expadd as the next move is superseded.

### Rechecked on the vLLM 0.17 C500 instance (2026-10-23)

- The long-decode headline numbers reproduce within 6%: 3.59x -> 3.54x and
  2.76x -> 2.67x for Qwen3-4B, 3.49x -> 3.39x and 2.86x -> 2.76x for Qwen3-8B,
  all against the project's own v7 path.
- The short-decode numbers do not reproduce: 3.31x -> 1.64x and 2.14x -> 1.21x
  for Qwen3-4B, 2.94x -> 1.59x and 2.20x -> 1.33x for Qwen3-8B.  The v7 kernel
  itself became about 1.9x faster since the original run (1375.59 -> 2608.15 at
  batch 128), while M1 stayed roughly where it was (4554.69 -> 4271.51), so the
  ratio against v7 has halved.  The long-decode v7 path was not optimised, which
  is why those ratios still hold.
- Prefix caching turns out to change these results by less than 1.5%: the
  prompts are short and the decode is long, so prefill is a small fraction.  The
  concern that the headline numbers were contaminated by prefix caching is not
  borne out.
- Against the MetaX vendor kernel, M1 is negative on 0.17 as well
  (-9.6% to -21.6%), matching the 0.28 measurements.

### Measured on C500 (vLLM 0.28, Qwen3-8B, GQ=4, head_dim=128)

- The cross-arm E2E comparison had two artifacts, both removed: vLLM's prefix
  caching (only the first arm paid the prefill, the later arms reused the cached
  prefix) and the M1 arm running UM2 after UM1.  `bench_e2e.py` now disables
  prefix caching by default and takes `--um {1,2}`.
- With the artifacts removed, M1 is within the run-to-run noise of the MetaX
  vendor kernel at short KV, and clearly behind it at medium and long KV with
  large batches: -15% at batch 64 and -19% at batch 128 for a medium-length
  prompt, up to -46% for a long one.
- An NP sweep (seqlen 1024, repeats 3) shows the split-count heuristic is
  suboptimal but not the main cause: the best NP recovers about two points at
  batch 16, while at batch 128 every NP stays between -17.6% and -24.2%.  The
  remaining gap is in the kernel.
- On vLLM 0.28 the v7 path does not dispatch at all, so the 3.59x figure from
  the 0.17 runs - which is relative to the project's own v7 kernel - cannot be
  reproduced there and must not be compared with vendor numbers.

### Measured on C500 (vLLM 0.28, MACA 3.8.2.6)

- With `PYTHONPATH` cleared, the entry point alone registered the backend in
  both the parent and the EngineCore: 28 `impl_constructed` events in the
  worker and 9 `m1_split_decode` dispatches through the project's own
  streaming harness, which now reports `m1_split_dispatch_verified: true`.
- At one shape (batch 4, 16 tokens, 0.6B merged model) the M1 candidate
  reached 147.25 tok/s against 197.81 tok/s for the MetaX vendor baseline, and
  TTFT p95 72.94 ms against 51.80 ms.  **M1 is behind the vendor path at this
  shape**; a full batch x sequence-length matrix on 0.28 is still outstanding.
  The 3.59x figure from the 0.17 runs is relative to the project's own v7
  kernel and must not be compared with vendor numbers.


## v1.4.1 (2026-10-17) - PyPI packaging revision

- Added a dedicated PyPI landing page focused on installation, API usage, C500
  setup, verified capabilities, and explicit support boundaries.
- Kept runtime and C500 kernel behavior unchanged from v1.4.0.

## v1.4.0 (2026-10-17) - C500 release candidate

This release candidate closes the v1.4 C500 validation cycle. It is validated
for MetaX C500 with MACA 3.5.3.20, MetaX PyTorch
`2.8.0+metax3.5.3.9`, and vLLM 0.17.0.

### Validated

- M1 split-KV decode was reproduced through real Qwen3-4B and Qwen3-8B vLLM
  generation paths, with dispatch evidence.
- Latest retest reached about 3.66x versus the project's v7 path for Qwen3-4B
  and about 1.37x for Qwen3-8B in the listed workloads.
- A 15,000-token Qwen3-4B prompt with `max_model_len=16384` completed vendor
  prefill plus M1 decode and generated 32 tokens successfully.
- Official-split `invalid argument` handling has a narrow vendor-retry guard;
  the latest long-context regression did not reproduce the earlier failure.
- The streaming TTFT/P95 harness is available, but the archived candidate
  record had zero M1 dispatch events and is not an M1 TTFT performance result.

### Explicitly not claimed

- `prefill_chunked_reference` is a correctness-first research prototype and
  is not connected to the production runtime dispatcher.
- vLLM 0.30.x, FP8, multi-card execution, and SGLang are not supported claims.
- The speedups are C500, workload, model, and baseline specific; they are not
  a general FlashAttention replacement claim.

## v1.4.0-dev (2026-10-16) - development line

This branch is based on the frozen `v1.3.0` public candidate. It is reserved for
follow-up engineering and does not claim completed prefill optimization, adaptive
threshold calibration, vLLM 0.30 compatibility, FP8 support, or multi-card support.

### Planned work
- Build a correctness-first prefill prototype and local reference tests.
- Define an adaptive dispatch interface without enabling uncalibrated thresholds by default.
- Add long-context accuracy and error-distribution test harnesses.
- Prepare a minimal C500 experiment matrix for prefill, TTFT/P95, and threshold calibration.
- Evaluate vLLM version compatibility only against a real target environment.

### Completed in this development snapshot
- Added `prefill_chunked_reference`, a correctness-first online-softmax prototype.
- Added local tests for GQA, causal masking, short chunks, mixed input dtypes, and invalid chunk sizes.
- Kept the prototype outside the runtime dispatcher; no production performance claim is made.
- Added long-context error summaries, safe-by-default adaptive policy, and vLLM version classification.
- Added a fixed C500 v1.4 experiment plan, JSON case matrix, and manifest generator.
- Added API and technical notes documenting the development-only contracts.

## v1.3.0 (2026-10-13 local candidate) - M1 paged-KV decode kernel

> 2026-10-07 的 Gate 4 数字（包括 3.67x、6.48x）保留为历史开发证据；
> 2026-10-13 的 64G C500 复测是当前申报和发布候选的主口径。

### 新增
- `csrc_native/m1_kernel.cpp` + `m1_binding.cpp`：split-KV + combine decode 内核
  （grid.z 分 chunk 部分状态 + combine 归并），统一 max（mode 10）与分桶惰性缩放
  （mode 11，默认，零代价消除溢出边界），cp_async 计数等待流水。
- `csrc_native/bench_e2e.py`：vLLM continuous batching 批次并发 E2E 基准。
- `csrc_native/test_m1.py`：稳健性矩阵（s1~s8192 / GQA 2,4,8 / bf16 / ovf 溢出攻击），
  支持按 tag 子进程隔离执行。
- `docs/gate4/`：收官报告、M3 接线证据、参考文献与调研记录、全部 smoke/bench JSON。
- `docs/gate4/E2E_大模型与守卫验证.md`：大模型端到端与守卫拒绝侧验证报告
  （Qwen3-4B / Qwen3-8B 吞吐矩阵、Qwen2.5-7B GQ=7 守卫闭环、跨模型一致性分析、
  PaddleOCR-VL GQ=8 全路径、Qwen3.5-9B HD=256 拒绝、TinyLlama HD=64 全路径）。

### 修复
- binding GQ 守卫收紧为当前已验证 contract `{2,4,8}`；GQ=3/5/6/7 在当前布局下实测会产生静默错误，其他未验证比率（如 GQ=16）不作支持承诺，不支持比率返回 -1
  并由 vLLM 插件自动落回 v7，杜绝非 2 幂 GQA 的静默错误结果。
- **整个 Llama 族在 vLLM 下的 decode 路径失效**：vLLM 传入的 q 是从融合 QKV buffer
  切出的非连续视图（batch 维按最大 batch 分配），`q.reshape()` 不保证连续，binding 的
  `q.is_contiguous()` 守卫同时拒绝 M1 与 v7 两条路径，使自研 decode 整体退化为
  vendor 直连。插件在 M1 与 v7 分支各补一次显式 `.contiguous()`（连续时为 no-op）。
- v7 路径确认上下文上限 4096（>4096 启动失败），测试侧加跳过守卫。

### 性能
- 内核级：M1 延迟为 vendor `flash_attn_with_kvcache` 的 2.95x–7.43x（当前仍慢于 vendor）；相对 v7 自研路径最高提升 42x。
- E2E（Qwen3-0.6B，continuous batching）：256tok/batch128 +32%；1024tok/batch64 4.39x；
  2048tok/batch32 5.31x；decode 派发 0 回退。
- E2E（Qwen3-4B，GQ=4/HD=128/36 层，continuous batching）：256tok/batch128 3.20x；
  256tok/batch64 2.13x；1024tok/batch32 3.67x；1024tok/batch16 2.76x；短序列
  64tok/batch16 持平。派发 0 回退，文本一致 3/4。
- E2E（Qwen3-8B，同形状 hidden 4096）：256tok/batch128 2.94x；256tok/batch64 2.20x；
  1024tok/batch32 3.49x；1024tok/batch16 2.86x。四个主场景与 4B 逐一复现、偏差 <9%
  —— split-KV 收益取决于 batch×序列形态而非模型规模。派发 0 回退，文本一致 3/4。
- 大模型上 v7 自研 decode 比 vendor 直连慢 3.2x（1383 vs 4453 tok/s @4B b128x256），
  M1 将其拉回 vendor 水平并略优（4428，-0.5%）——split-KV 是自研 decode 可用的前提。
- GQ 守卫拒绝侧真实模型闭环（Qwen2.5-7B-Instruct，28Q/4KV = GQ=7）：三档 dispatch
  全部 `native_decode`、`m1_split_decode` 出现 0 次，吞吐差异 <1%，生成文本与 v7
  4/4 完全一致 —— 非 2 幂 GQA 被干净拒绝且不影响正确性。
- E2E（Qwen2.5-7B-Instruct GQ=7，continuous batching）：b16×64 持平、b32×256 持平
  （守卫拒绝，三档均落回 v7），文本 4/4。
- **GQ=8 全路径打通（PaddleOCR-VL，16Q/2KV，continuous batching）**：b16×64 1.20x；
  b64×256 1.53x；b32×1024 2.47x。派发 1134/4590/18414 次 `m1_split_decode`、0 回退，
  文本 4/4。
- HD=256 回退路径（Qwen3.5-9B，GQ=4 合法但 head_dim=256 超出 M1 contract）：
  vLLM official split 现在在进入 MXFlashAttn 公共 API 前交回原始 MetaX/vendor
  KV-cache 实现。修复版真实生成成功，M1 dispatch=0，M1-UM/M1-UM2 均为 4/4
  文本匹配；直接调用公共 API 仍显式拒绝，不静默计算。
- **GQ=5 守卫拒绝侧真实模型闭环（Qwen2.5-14B-Instruct，40Q/8KV = GQ=5，HD=128，48 层）**：内核 binding 层明确拒绝（`split kernel unsupported config: D=128 GQ=5`），三档 `m1_split_decode` 均为 0。另确认 **GQ=6 客观不可得**：40+ 个主流 checkpoint 中的 GQ=6 全部 head_dim=256，会被 API 层先拒。定点对比实测 v7 vs v7 = 4/4、v7 vs M1 = 4/4，守卫路径文本逐 token 一致。
- **HD=64 × GQ=8 全路径打通（TinyLlama-1.1B-Chat-v1.0，32Q/4KV，continuous batching）**：
  b16×64 0.97x（发射延迟区持平）；b64×256 **2.96x**；b32×1024 **6.48x**。派发
  1386/5610/22506 次 `m1_split_decode`、0 回退，文本 3/4。**至此
  `{GQ∈{2,4,8} × HD∈{64,128}}` 全部 6 个格子均有真实模型 E2E 证据**。修复 q 非连续
  缺陷后，HD=64 上非 split 的 v7 仅 177 tok/s（b32×1024）而 M1 达 1150 —— split-KV
  是该形状 decode 可用的前提，比 4B/8B 上的退化更极端。

### 依赖
- vLLM 接线：`integrations/vllm/vllm_plugin.py` 增加 `MXFA_M1_DECODE=1` 门控分支
  （NP 启发式 + 异常自动落回 v7），`MXFA_M1_UM` 控制 softmax 模式（默认 2=分桶）。

### 2026-10-13 C500 64G 复测

- 环境：MetaX C500 64G、MACA 3.5.3.20、PyTorch
  `2.8.0+metax3.5.3.9`、vLLM 0.17.0。
- Qwen3-4B：batch=128/256 token 为 3.31x，batch=32/1024 token 为 3.59x，
  相对项目 v7，且由 `m1_split_decode` dispatch 证实。
- Qwen3-8B batch=16/256 token 为 1.40x；PaddleOCR-VL GQ=8 batch=16/64 token
  为 1.19x。结果用于跨模型和 GQA 形状复核，不外推为固定倍率。
- 修复 vLLM official split 的 head_dim=256 回退，并完成 Qwen3.5-9B 真实生成验证。


## v1.1.0-vendor-wiring

- Added explicit `vendor_direct` dispatch for the MetaX flash-attn wheel.
- Added `mxmac_aten_correctness` as the named ATen extension fallback.
- Vendor call and ATen fallback failures retain their reasons in `DispatchInfo` and vLLM dispatch JSONL.
- Kept v1.0 evidence as provenance; the 36-case model candidate remains slower than vendor and must be rerun on C500 after this wiring change.

