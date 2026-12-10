# Daemon protocol 2 (v0.1.7)

`parakeet protocol-version` prints `2`. `serve` writes UTF-8 NDJSON events to
stdout, with human-readable diagnostics on stderr. Plain-transcript consumers
must read the `text` field of `complete` events. Newlines inside text are escaped.

Protocol 2 is a superset of protocol 1: a client that sends protocol-1 commands
receives exactly the protocol-1 event stream. The additions are opt-in interim
events for a session that asks for them: `partial` text and `tick` silence.

Send one newline-terminated command per Unix socket connection:

```json
{"command":"start","session_id":"a-client-generated-unique-id"}
{"command":"start","session_id":"…","partials":true}
{"command":"start","session_id":"…","vocabulary":["Superkeet","kubectl"]}
{"command":"stop","session_id":"a-client-generated-unique-id"}
```

A command may be up to 64 KiB (v0.1.14; 4 KiB before).

Replies include `status`, `state`, `session_id`, and `protocol_version`. Since
v0.1.14 they also carry `features`, the abilities added without a protocol bump:
`["vocabulary","early_start","capture_lost"]`. A client checks the list before
relying on one; an engine without the list has none of them. `start`
acknowledges only after the microphone stream starts. A busy engine rejects a
second start. `stop` acknowledges the request while the engine remains busy;
only `complete` ends the session. Supplied IDs must match for stop/cancel.

```json
{"type":"session_started","session_id":"…"}
{"type":"tick","session_id":"…","audio_ms":510,"trailing_silence_ms":0}
{"type":"partial","session_id":"…","text":"Open the notes up","sequence":1,"truncated":false}
{"type":"tick","session_id":"…","audio_ms":1020,"trailing_silence_ms":0}
{"type":"partial","session_id":"…","text":"Open the notes app and create a","sequence":2,"truncated":false}
{"type":"transcribing","session_id":"…"}
{"type":"complete","session_id":"…","status":"ok","text":"First line.\nSecond line.","failed_segments":0,"dropped_samples":0,"duration":12.0,"inference_time":0.8,"stages":{"vad":0.1,"mel":0.05,"encoder":0.6,"decoder":0.05},"message":null}
```

`complete` also carries `capture_lost` (v0.1.14), described under
[Losing the microphone](#losing-the-microphone).

`stages` splits `inference_time` into seconds spent in VAD, the mel spectrogram,
the encoder, and the decoder, summed over the session's segments. A segment with
no speech spends time only in VAD. Clients that ignore unknown fields need no
change. At startup the engine also writes `Model loaded in …` to stderr
with the VAD check and recognizer load times.

Completion status is `ok`, `partial`, `empty`, or `error`. Empty sessions and
capture-start failures also complete. Loss with no recovered text is `error`,
not `empty`. `failed_segments` includes inference/VAD failures and panics;
`dropped_samples` is the 16 kHz-equivalent count of callback or recognition-queue
overruns. A successful engine result cannot detect every acoustic misrecognition.

`status`, `cancel`, `shutdown`, bare commands, `toggle`, SIGUSR1 (toggle), and
SIGUSR2 (stop) remain available. Legacy clients may omit IDs; the engine generates
one at start. `capture` waits for a speech endpoint or thirty seconds, then returns
the result on its socket, including `transcript_status` and loss counters.
`capture` never streams partials.

## Interim text (`partial`)

When `start` carries `"partials": true`, the engine streams its current best
reading of the recording roughly every 0.5 s of captured audio (0.75 s before
v0.1.9), once at least
0.4 s is pending. Partials are **advisory**: they are decoded from audio that no
committed segment owns yet, and the final `complete` text comes only from the
committed pipeline described below, which partials never alter. A client must
treat the `complete` text as authoritative and may see a partial's last word
change or disappear in the next one.

- `text` is the running transcript: tokens from every committed segment plus a
  fresh decode of the uncommitted tail. Each partial replaces the previous one.
- `sequence` starts at 1 and increases by one per emitted partial within a
  session. Unchanged text is not repeated.
- `audio_ms` (v0.1.9+) is how much of the recording the preview had heard, in
  milliseconds from `start`. It lines interim text up with the audio; clients
  that don't need it can ignore it.
- `truncated` is true when the uncommitted tail exceeded 15 s and only its
  newest 15 s were decoded, so `text` may skip a stretch between its committed
  prefix and its newest words. Below 15 s it is always false.
- Every preview decode appends 0.3 s of silence to the audio before encoding.
  Without it the TDT decoder invents a tail for audio cut mid-phoneme
  ("open the notes and I'm not going to be able to do it" for 0.75 s of
  "open the notes app"); with it the same audio reads "Open the notes up".
- Partials stop as soon as `stop` or `cancel` is received; `transcribing` and
  `complete` follow as before. All three event kinds are written by the same
  thread, so a `partial` can never arrive after its session's `complete`.
- Previews travel on a separate single-slot queue. When the recognizer is busy
  the slot holds the newest preview offered (v0.1.13; earlier engines kept the
  oldest), so the decode that follows is never of stale audio. Previews cannot
  displace a committed segment and are never counted in `dropped_samples` or
  `failed_segments`.

Cost: each partial re-encodes the uncommitted tail (about 30 ms plus 14 ms per
second of audio on Apple Silicon CPU), so a 10 s utterance costs ~150 ms per
tick and the 15 s cap bounds it at ~250 ms. Sessions without `partials` do no
extra work.

`parakeet transcribe recording.wav --session --partials --format json` replays a
file through the same cadence and preview code and prints the `tick` and
`partial` lines before the `complete` line, so interim output can be checked
without a microphone.

## Measured silence (`tick`)

A session started with `"partials": true` also receives a `tick` event on every
preview-cadence tick, whether or not the text changed, and even when the worker
is busy and skips that tick's preview:

```json
{"type":"tick","session_id":"…","audio_ms":6120,"trailing_silence_ms":740,"decoded_ms":5610}
```

Since v0.1.13 a pause also sends ticks of its own, between cadence ticks:

- One tick the moment the silence after speech reaches 128 ms. If at least
  0.25 s of audio has arrived since the last preview, this tick takes one, so
  the words just before the pause are decoded now instead of at the next
  cadence tick, and the 0.5 s cadence restarts from it. A pause that follows a
  preview more closely is reported without another decode.
- One more for every further 64 ms of that silence, up to 1.6 s. These carry
  no preview. After 1.6 s only cadence ticks remain, so an open microphone that
  hears nothing sends two ticks a second, as before.
- Silence before the first word of a session is not a pause and sends none.

A client that acts once a sentence has ended in 300 ms of silence, or ends an
utterance at 900 ms, therefore hears about it within 64 ms of the threshold
instead of up to 500 ms later, and the decode started at 128 ms has usually
finished by then.

`decoded_ms` (v0.1.13) is the `audio_ms` of the newest preview decode that has
finished, whether or not its text differed from the previous partial, and 0
before the first. The latest `partial` is the text of everything said so far
once `decoded_ms` reaches the end of the speech, `audio_ms -
trailing_silence_ms`. Until then the last words may be missing from it, and a
client that acts on the text should wait for a later tick. Allow about two
chunks (64 ms) of slack: the end of speech is rounded up to a chunk boundary. A
tick that reports a decode is always written after that decode's `partial`.

- `audio_ms` means what it means on `partial`: how much of the recording had
  arrived when the tick was taken. The partial decoded at that moment carries
  the same value and is written after the tick.
- `trailing_silence_ms` is the audio since the end of the last 512-sample
  (32 ms) chunk whose Silero speech probability was at least 0.5. It is 0 when
  the latest chunk is speech, and before any speech it equals the audio heard
  so far. Audio short of a whole chunk is not counted yet, so the value can lag
  `audio_ms` by up to 31 ms.
- The session runs its own Silero instance over each chunk once, as it arrives,
  so a tick costs the same at 1 s as at 60 s. The recognizer's VAD scan stops
  at the first speech chunk and cannot provide this.
- A client can end an utterance on silence measured in audio time, for example
  on the first tick of at least 900 ms once speech has been heard. Gaps between
  partials can't serve: their arrival depends on decode time, and a word spoken
  just before a tick is often missing from that tick's text.
- Ticks are written by the collection thread, which the CPAL callback never
  waits on, so a slow decode can't delay them. They stop as soon as `stop` or
  `cancel` arrives and never follow the session's `transcribing` event.
- The session never depends on the VAD. If the model fails to load at `start`,
  the session starts and records without ticks. If it fails on a chunk
  mid-session, ticks stop there and recording and `partial` events go on. Both
  cases log to stderr. A failed chunk is never reported as silence, because a
  client would end an utterance the user is still speaking.
- A client must keep a fallback for a session that sends no ticks or whose ticks
  stop, for example the timer it would use with an engine that predates ticks.
- `capture` sessions and sessions without `partials` never receive ticks.
  Engines up to v0.1.11 never send them, and v0.1.12 sends cadence ticks only,
  without `decoded_ms`. Clients that ignore unknown event types and fields need
  no change, and `protocol_version` stays 2.

Cost: `start` loads the session's Silero instance (about 17 ms on Apple Silicon)
and each 32 ms chunk costs about 60 µs of CPU, under 0.2% of one core.

## Vocabulary (v0.1.14)

`start` may carry `vocabulary`: up to 256 words or names, each up to 80
characters, that the client expects to hear. `capture` does not take one. The
list applies to that session only; a `start` without it favours nothing.
`transcribe --session --vocabulary <TERM>` (repeatable) replays a file the same
way and prints how many of the terms the model's pieces can spell.

How it works (`src/model/bias.rs`): the terms are compiled into a trie over
every way the tokenizer's pieces can spell them. At a frame where the model
emits a piece, the pieces that start or continue a term get 8 nats added to
their logit, so a term wins where the model already found it nearly as likely
as its first choice. The bias never turns a blank into a piece, so it cannot
write into silence.

Greedy decoding cannot take a choice back, so a boosted piece opens a trial
with a decoder checkpoint. The trial stands only if all of these hold;
otherwise the decoder returns to the checkpoint and reads that stretch as it
would have without the list:

- the whole term follows and ends at a word boundary;
- over its boosted pieces the term was at most 1.25 × the boost behind the
  model's own choices in total;
- its pieces are no more than 5 encoder frames apart inside a word and 12
  between the words of a term;
- it has at least four fifths of the letters that a plain reading of the same
  frames wrote. Each segment is decoded without the list first to have that
  reading; without the check a term swallowed its neighbours ("I have no
  notion" came out as "I have Notion").

The word after a term keeps the plain reading's letter case, because the model
otherwise capitalises it as if in a title ("Homebrew Cask").

What a client should expect:

- A listed term is written with the client's spelling and case wherever the
  model hears it, including where the speaker meant the everyday word: with
  `Linear` listed, "a linear search" can come out as "a Linear search".
- Words that sound like a listed term can be rewritten to it ("cloud flared"
  became "Cloudflare" in two control clips).
- A session with a vocabulary decodes every segment twice. The decoder is the
  smallest stage (about 5% of inference time; see `stages`).
- If the favoured pass fails, the plain reading is used and the failure is
  written to stderr.
- `PARAKEET_VOCABULARY_BOOST=<nats>` in the daemon's environment overrides the
  boost, for measurement.

Measured on 96 synthetic clips (macOS `say`, three US English voices, INT8
model): 36 sentences holding 99 occurrences of 30 listed names, and 60 control
clips of everyday sentences with the same 30 names listed.

| Boost (nats) | Names written exactly | Control clips changed | Target clips that lost words |
|---|---|---|---|
| none | 21 of 99 | – | – |
| 6 | 51 of 99 | 2 of 60 | 0 |
| 8 (default) | 58 of 99 | 5 of 60 | 0 |
| 10 | 58 of 99 | 8 of 60 | 0 |

The control changes at the default: "parakeet" capitalised to the listed
"Parakeet" in two clips, "a linear equation" to "a Linear equation" in one,
and "the cloud flared orange" to "the Cloudflare orange" in two.

No human recordings have been measured. A name the model hears as quite
different sounds ("kubectl" as "cube control") stays wrong at any boost that
leaves the controls alone; a client-side "sounds like" rule covers those.

## Starting before the model has loaded (v0.1.14)

`serve` opens its socket before it loads the recognizer, so it answers `status`
within tens of milliseconds of launch instead of after the load (about 0.6 s on
an M2 Pro, INT8). A `start` that arrives during the load opens the microphone
at once and is acknowledged as usual; its audio waits in the session's queues
and is recognised once the model is ready. Measured here: `status` answered
17 ms after launch against 624 to 886 ms for v0.1.13, and a `start` sent at
launch was acknowledged at 58 ms with the session's text complete. That
measurement used the file device below, not a physical microphone.

If the model cannot be loaded, the daemon writes `Could not load the speech
model: …` to stderr, removes its socket and pid file, and exits with status 1.
A session started meanwhile ends with the process.

## Losing the microphone

When the input device disconnects or reports a stream error during a session,
the session ends on its own without a `stop`: the audio captured up to then is
recognised and `complete` arrives with status `partial` (or `error` when no
text was recovered), the reason in `message`, and, since v0.1.14,
`"capture_lost": true`. `capture_lost` is `false` on every other completion,
so a client can tell a lost device from audio that failed to decode.

A segment whose recognition fails or panics is tried once more before it is
counted in `failed_segments` (v0.1.14).

## The end of a take

`stop` cuts trailing audio quieter than 0.01 of full scale and pads 0.3 s of
silence, so room tone after the last word is not read as speech. Quiet word
endings fall under that level too. Since v0.1.14 the cut audio is kept beside
the segment and the Silero model, primed with up to a second of what precedes
it, is asked where speech ends inside it; the part up to the last chunk it
scores as speech (probability 0.5 or more) is put back before decoding.

Measured on 30 synthetic clips per level with added room tone, counting takes
whose last word came out right:

| Peak level | v0.1.13 cut | v0.1.14 | Nothing cut |
|---|---|---|---|
| 0.5 | 28 | 29 | 28 |
| 0.1 | 17 | 25 | 26 |
| 0.05 | 15 | 21 | 22 |
| 0.03 | 10 | 18 | 17 |
| 0.02 | 12 | 16 | 15 |

No clip gained invented words after its last one. The model reads a take as a
whole, so restoring a tail can also change words earlier in it: of 198
normal-level clips in ten languages, 41 read differently from v0.1.13 without
any vocabulary, 17 with fewer word errors and 9 with more (299 errors against
285 in 2,165 words). Two known cases that got worse: Superkeet's
`repeated-answers` fixture, wrong in both versions, went from "AAA a grade, a
grade" to "AAA agrade, agrade."; and an English sentence followed by French
from a voice the model cannot read came back empty where v0.1.13 kept the
English sentence. A file cut at the old trim point reads identically in both
versions.

## A file as the microphone (v0.1.14)

`serve --device file:/path/to/recording.wav` plays a WAV file in real time in
place of an input device, so the daemon can be driven end to end without a
microphone. The end of the file is reported as a device disconnect. It is a
test device and replaces capture only; everything after capture is the code a
real session runs.

## Keeping the microphone warm between sessions

A client that records one utterance after another (a listening session) loses
whatever is said between `stop` and the next `start`: the engine refuses a new
`start` until the previous session's `complete`, and opening the device takes
time too. Since v0.1.10, `{"command":"stop","session_id":…,"keep_warm":true}`
keeps the capture stream open after the session ends. Audio heard from that
point on is buffered (the newest 3 s) and becomes the beginning of the next
session when `start` arrives. Nothing is transcribed twice: audio queued before
`stop` belongs to the ending session, everything after to the next one.

- If no `start` follows within 5 s the microphone closes on its own.
- `cancel`, capture mode and capture errors never keep the microphone warm.
- Older engines ignore the field and simply close the microphone.

## Parent process watch

When the daemon is started with `PARAKEET_PARENT_PID=<pid>` in its environment
(v0.1.10+), it checks once a second that it is still that process's child and
shuts down cleanly, removing its socket and pid file, once the parent is gone.
A client that crashes or is force-quit therefore can't leave the model loaded
and the microphone open. Older engines ignore the variable.

## Audio pipeline

The daemon lives in `src/serve.rs`. `DaemonContext` owns shared control state;
`src/serve/protocol.rs`, `collection.rs`, `runtime.rs` and `worker.rs` handle
wire messages, audio collection, runtime files and inference delivery. The wire
version is defined once by `DAEMON_PROTOCOL_VERSION` in `src/lib.rs`. CPAL
capture and collection stay on their own thread. The callback never waits for
recognition. It counts failed queue sends. Stop freezes callback ingress before
draining queued samples and flushing the streaming resampler's fractional tail.

The collector emits 25.6-second owned spans plus 0.64 seconds of encoder context
on each side. Every accepted sample has exactly one owner; no sliding window
evicts old speech. Both encoder and decoder see overlapping boundary context;
only tokens positioned in the owned encoder-frame span are emitted. Token sequences are joined
without text-based deduplication, so deliberate repeated answers are preserved
whenever recognized. Queues have bounded memory and report any overrun.
`Segmenter::preview` copies the uncommitted tail for interim decodes without
changing segmentation; `PreviewCadence` decides when.

`parakeet transcribe recording.wav --session --format json` replays the same
segmenter/recognizer and tail finalization. It does not exercise a physical input
device. Superkeet's `Tests/AudioRegression` contains prompts, synthetic-fixture
generation, exact critical-word/count gates, WER checks and provenance.

Validation:

```bash
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --locked
cargo build --release --locked --bin parakeet
```

The original `listen` command keeps its existing API; the bounded pipeline is
used by `serve` and `transcribe --session`.
