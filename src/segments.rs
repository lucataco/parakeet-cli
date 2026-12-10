use crate::vad::SilenceMeter;

pub const FRAME_SAMPLES: usize = 1280;
pub const CORE_SAMPLES: usize = FRAME_SAMPLES * 320;
pub const CONTEXT_SAMPLES: usize = FRAME_SAMPLES * 8;

/// How much new audio must arrive between two interim previews (0.5 s).
/// Voice-command clients act on interim text while the user is still
/// speaking, so this bounds how stale their view of the utterance can be.
pub const PREVIEW_INTERVAL_SAMPLES: usize = 8_000;
/// Audio that must be pending before the first preview is worth running (0.4 s).
pub const PREVIEW_MIN_SAMPLES: usize = 6_400;
/// Longest owned span a preview re-encodes (15 s). Beyond this the preview
/// covers only the newest audio and is reported as truncated, which keeps the
/// per-tick cost bounded however long the utterance grows.
pub const PREVIEW_MAX_OWNED_SAMPLES: usize = 16_000 * 15;
/// Silence appended to every preview and to the last committed segment (0.3 s).
/// Audio cut mid-phoneme makes the decoder invent a tail ("open the notes and
/// I'm not going to be able to do it" for 0.75 s of "open the notes app"); a
/// short silent run-out lets it finish the last word instead. Measured: 0.3 s
/// of digital zeros after the last speech removes the effect; analog room tone
/// does not substitute. More than 0.3 s after a clean cut gives no further
/// benefit and can hallucinate.
pub const PREVIEW_TAIL_SILENCE_SAMPLES: usize = 4_800;
/// Trailing silence at which a pause gets a tick of its own (0.128 s, four VAD
/// chunks), with a fresh preview. A client acts once a sentence has ended in
/// about 0.3 s of silence; decoding the words before the pause this early
/// means their text is ready by then, instead of up to 0.5 s later at the next
/// cadence tick.
pub const PAUSE_TICK_SILENCE_SAMPLES: usize = 2_048;
/// While a pause lasts, how much more silence each further tick reports
/// (0.064 s, two VAD chunks), so a client's own silence threshold is met within
/// one step of being crossed.
pub const PAUSE_TICK_INTERVAL_SAMPLES: usize = 1_024;
/// Pause ticks stop after this much silence (1.6 s); the cadence ticks go on.
/// A microphone left open between commands is silent for minutes.
pub const PAUSE_TICK_WINDOW_SAMPLES: usize = 25_600;
/// Audio that must have arrived since the last preview before a pause takes
/// another (0.25 s). Short gaps between words reach the pause threshold too,
/// and this keeps them from adding more than four decodes a second.
pub const PAUSE_PREVIEW_MIN_GAP_SAMPLES: usize = 4_000;
/// Samples below this amplitude are trailing room tone, not speech. Through-air
/// MacBook rest is ~0.002 peak; voiced speech on that path is typically >0.05.
const TRAILING_ROOM_TONE: f32 = 0.01;

/// Speech probability at which a 512-sample chunk counts as speech.
const SPEECH_PROBABILITY: f32 = 0.5;
/// 16 kHz samples the voice-activity model takes at a time.
const SPEECH_CHUNK_SAMPLES: usize = 512;
/// Kept audio replayed to the voice-activity model before the trimmed tail, so
/// it hears the tail as the end of a sentence and not as a cold start (1 s).
const TAIL_CONTEXT_SAMPLES: usize = SPEECH_CHUNK_SAMPLES * 31;

#[derive(Debug)]
pub struct Segment {
    pub samples: Vec<f32>,
    pub owned_start: usize,
    pub owned_end: usize,
    /// The last segment only: the audio after the last loud sample, which
    /// `finish` left out as room tone. A quiet word ending is below the same
    /// level, so the recognizer checks this for speech and puts it back.
    pub trimmed_tail: Vec<f32>,
}

impl Segment {
    /// How much of the trimmed tail is speech, by `speech_probability` (the
    /// voice-activity model, one 512-sample chunk at a time): the end of its
    /// last speech chunk, in samples from the start of the tail.
    pub fn speech_in_trimmed_tail<E>(
        &self,
        mut speech_probability: impl FnMut(&[f32]) -> Result<f32, E>,
    ) -> Result<usize, E> {
        if self.trimmed_tail.is_empty() {
            return Ok(0);
        }
        let kept = self
            .samples
            .len()
            .saturating_sub(PREVIEW_TAIL_SILENCE_SAMPLES);
        let context = kept.min(TAIL_CONTEXT_SAMPLES) / SPEECH_CHUNK_SAMPLES * SPEECH_CHUNK_SAMPLES;
        for chunk in self.samples[kept - context..kept].chunks(SPEECH_CHUNK_SAMPLES) {
            speech_probability(chunk)?;
        }
        let mut speech_end = 0;
        for (index, chunk) in self.trimmed_tail.chunks(SPEECH_CHUNK_SAMPLES).enumerate() {
            let mut padded = [0.0; SPEECH_CHUNK_SAMPLES];
            padded[..chunk.len()].copy_from_slice(chunk);
            if speech_probability(&padded)? >= SPEECH_PROBABILITY {
                speech_end = index * SPEECH_CHUNK_SAMPLES + chunk.len();
            }
        }
        Ok(speech_end)
    }

    /// This segment with the first `count` samples of its trimmed tail put
    /// back before the silent run-out.
    pub fn restoring_tail(&self, count: usize) -> Segment {
        let count = count.min(self.trimmed_tail.len());
        let kept = self
            .samples
            .len()
            .saturating_sub(PREVIEW_TAIL_SILENCE_SAMPLES);
        let mut samples = self.samples[..kept].to_vec();
        samples.extend_from_slice(&self.trimmed_tail[..count]);
        samples.extend(std::iter::repeat_n(0.0, PREVIEW_TAIL_SILENCE_SAMPLES));
        Segment {
            owned_start: self.owned_start,
            owned_end: samples.len(),
            samples,
            trimmed_tail: self.trimmed_tail[count..].to_vec(),
        }
    }
}

/// A best-effort look at audio that has not yet been committed to a segment.
/// Interim text derived from it is advisory; the final transcript comes only
/// from committed segments.
#[derive(Debug)]
pub struct Preview {
    pub segment: Segment,
    /// True when older pending audio was left out to bound the encode cost, so
    /// the preview's text may be missing a stretch before its first word.
    pub truncated: bool,
    /// Session audio received when the preview was taken (16 kHz samples), so
    /// a client can line interim text up with the recording.
    pub audio_samples: usize,
}

#[derive(Default)]
pub struct Segmenter {
    pending: Vec<f32>,
    left_context: usize,
    received: usize,
}

impl Segmenter {
    pub fn push(&mut self, samples: &[f32]) -> Vec<Segment> {
        self.received += samples.len();
        self.pending.extend_from_slice(samples);
        let mut ready = Vec::new();
        while self.pending.len() >= self.left_context + CORE_SAMPLES + CONTEXT_SAMPLES {
            let end = self.left_context + CORE_SAMPLES;
            ready.push(Segment {
                samples: self.pending[..end + CONTEXT_SAMPLES].to_vec(),
                owned_start: self.left_context,
                owned_end: end,
                trimmed_tail: Vec::new(),
            });
            self.pending.drain(..end - CONTEXT_SAMPLES);
            self.left_context = CONTEXT_SAMPLES;
        }
        ready
    }

    pub fn finish(&mut self) -> Option<Segment> {
        let mut samples = std::mem::take(&mut self.pending);
        let start = std::mem::take(&mut self.left_context);
        if samples.len() <= start {
            return None;
        }
        let trimmed_tail = samples.split_off(owned_end_after_trimming_room_tone(&samples, start));
        samples.extend(std::iter::repeat_n(0.0, PREVIEW_TAIL_SILENCE_SAMPLES));
        Some(Segment {
            owned_start: start,
            owned_end: samples.len(),
            samples,
            trimmed_tail,
        })
    }

    /// Samples held back that no committed segment owns yet.
    pub fn owned_pending(&self) -> usize {
        self.pending.len().saturating_sub(self.left_context)
    }

    /// Copies the uncommitted audio for an interim decode without changing
    /// segmentation. The newest `max_owned` owned samples are kept, preceded by
    /// up to one context span so the encoder sees the same left context a
    /// committed segment would. Returns `None` when nothing is pending.
    pub fn preview(&self, max_owned: usize) -> Option<Preview> {
        let owned = self.owned_pending();
        if owned == 0 {
            return None;
        }
        let (window_start, owned_start) = if owned <= max_owned {
            (0, self.left_context)
        } else {
            let owned_start_index = self.pending.len() - max_owned;
            let context = CONTEXT_SAMPLES.min(owned_start_index);
            (owned_start_index - context, context)
        };
        let mut samples = self.pending[window_start..].to_vec();
        samples.extend(std::iter::repeat_n(0.0, PREVIEW_TAIL_SILENCE_SAMPLES));
        Some(Preview {
            segment: Segment {
                owned_start,
                owned_end: samples.len(),
                samples,
                trimmed_tail: Vec::new(),
            },
            truncated: owned > max_owned,
            audio_samples: self.received,
        })
    }
}

fn owned_end_after_trimming_room_tone(samples: &[f32], owned_start: usize) -> usize {
    let owned_start = owned_start.min(samples.len());
    match samples[owned_start..]
        .iter()
        .rposition(|sample| sample.abs() >= TRAILING_ROOM_TONE)
    {
        // Keep the last loud sample only. Analog hangover after it is room tone
        // that makes the decoder invent a tail; digital zeros follow instead.
        Some(relative) => owned_start + relative + 1,
        None => samples.len(),
    }
}

/// Decides when enough new audio has accumulated for another interim preview.
/// Sample counts rather than wall-clock time keep the policy deterministic.
#[derive(Debug, Default)]
pub struct PreviewCadence {
    since_last: usize,
}

impl PreviewCadence {
    /// Records `new_samples` of arriving audio and returns true when a preview
    /// should be produced now, given `owned_pending` uncommitted samples.
    pub fn observe(&mut self, new_samples: usize, owned_pending: usize) -> bool {
        self.since_last += new_samples;
        if self.since_last >= PREVIEW_INTERVAL_SAMPLES && owned_pending >= PREVIEW_MIN_SAMPLES {
            self.since_last = 0;
            true
        } else {
            false
        }
    }
}

impl PreviewCadence {
    /// A preview was just taken off-cadence, so the next one is a full interval away.
    fn restart(&mut self) {
        self.since_last = 0;
    }

    /// Whether enough audio has arrived since the last preview for a pause to take one.
    fn allows_pause_preview(&self) -> bool {
        self.since_last >= PAUSE_PREVIEW_MIN_GAP_SAMPLES
    }
}

/// Decides when a pause in speech deserves a tick of its own, between cadence
/// ticks. Counts trailing silence in samples, like `PreviewCadence`.
#[derive(Debug, Default)]
pub struct PauseCadence {
    /// Trailing silence the last pause tick reported; zero while speech goes on.
    reported: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseTick {
    /// The pause just reached `PAUSE_TICK_SILENCE_SAMPLES`.
    Began,
    /// The same pause grew by another `PAUSE_TICK_INTERVAL_SAMPLES`.
    Continues,
}

impl PauseCadence {
    pub fn observe(&mut self, trailing_silence: usize) -> Option<PauseTick> {
        if trailing_silence < PAUSE_TICK_SILENCE_SAMPLES {
            self.reported = 0;
            return None;
        }
        if trailing_silence > PAUSE_TICK_WINDOW_SAMPLES {
            return None;
        }
        if self.reported == 0 {
            self.reported = trailing_silence;
            return Some(PauseTick::Began);
        }
        if trailing_silence >= self.reported + PAUSE_TICK_INTERVAL_SAMPLES {
            self.reported = trailing_silence;
            return Some(PauseTick::Continues);
        }
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Tick {
    pub audio_samples: usize,
    pub trailing_silence_samples: Option<usize>,
    /// Whether an interim preview should be decoded now. Every cadence tick
    /// asks for one, and so does the tick that opens a pause, because the words
    /// just before the pause are the ones no preview has heard yet.
    pub preview: bool,
}

pub struct Ticker {
    cadence: PreviewCadence,
    pause: PauseCadence,
    silence: Option<SilenceMeter>,
}

impl Ticker {
    pub fn new(silence: Option<SilenceMeter>) -> Self {
        Self {
            cadence: PreviewCadence::default(),
            pause: PauseCadence::default(),
            silence,
        }
    }

    pub fn observe(&mut self, segmenter: &Segmenter, samples: &[f32]) -> Option<Tick> {
        if let Some(Err(error)) = self.silence.as_mut().map(|silence| silence.push(samples)) {
            eprintln!("Silence VAD failed; no more ticks this session: {error:#}");
            self.silence = None;
        }
        let pending = segmenter.owned_pending();
        let on_cadence = self.cadence.observe(samples.len(), pending);
        // Silence before the first word is not a pause; it has no sentence to end.
        let pause = self
            .silence
            .as_ref()
            .filter(|silence| silence.heard_speech())
            .and_then(|silence| self.pause.observe(silence.trailing_samples()));
        if !on_cadence && pause.is_none() {
            return None;
        }
        let preview = on_cadence
            || (pause == Some(PauseTick::Began)
                && pending >= PREVIEW_MIN_SAMPLES
                && self.cadence.allows_pause_preview());
        if preview {
            self.cadence.restart();
        }
        Some(Tick {
            audio_samples: segmenter.received,
            trailing_silence_samples: self.silence.as_ref().map(SilenceMeter::trailing_samples),
            preview,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ten_minutes_preserves_every_sample_in_order_exactly_once() {
        let mut segmenter = Segmenter::default();
        let count = 16000 * 600;
        let mut next = 0;
        for offset in (0..count).step_by(997) {
            let chunk: Vec<f32> = (offset..(offset + 997).min(count))
                .map(|i| i as f32)
                .collect();
            for segment in segmenter.push(&chunk) {
                assert!(segment.samples.len() <= CORE_SAMPLES + 2 * CONTEXT_SAMPLES);
                for sample in &segment.samples[segment.owned_start..segment.owned_end] {
                    assert_eq!(*sample, next as f32);
                    next += 1;
                }
            }
        }
        let segment = segmenter.finish().unwrap();
        let audio_end = segment.owned_end - PREVIEW_TAIL_SILENCE_SAMPLES;
        for sample in &segment.samples[segment.owned_start..audio_end] {
            assert_eq!(*sample, next as f32);
            next += 1;
        }
        assert_eq!(next, count);
        assert!(
            segment.samples[audio_end..]
                .iter()
                .all(|sample| *sample == 0.0)
        );
        assert_eq!(segment.owned_end, segment.samples.len());
        assert!(segmenter.finish().is_none());
    }

    #[test]
    fn immediate_stop_keeps_sub_vad_frame_tail() {
        let mut segmenter = Segmenter::default();
        assert!(segmenter.push(&[0.2; 501]).is_empty());
        let tail = segmenter.finish().unwrap();
        assert_eq!(
            tail.samples.len(),
            501 + PREVIEW_TAIL_SILENCE_SAMPLES,
            "a sub-window stop still owns its samples, plus the silent run-out the decoder needs"
        );
        assert_eq!(&tail.samples[..501], &[0.2; 501]);
        assert!(tail.samples[501..].iter().all(|sample| *sample == 0.0));
    }

    #[test]
    fn finish_drops_trailing_room_tone_then_appends_silent_runout() {
        let mut segmenter = Segmenter::default();
        let mut audio = vec![0.2; 1_600];
        audio.extend(std::iter::repeat_n(0.001, 8_000));
        assert!(segmenter.push(&audio).is_empty());
        let tail = segmenter.finish().unwrap();
        assert_eq!(
            tail.samples.len(),
            1_600 + PREVIEW_TAIL_SILENCE_SAMPLES,
            "room tone after the last loud sample is dropped; digital zeros are appended"
        );
        assert_eq!(&tail.samples[..1_600], &[0.2; 1_600]);
        assert!(tail.samples[1_600..].iter().all(|sample| *sample == 0.0));
        assert_eq!(tail.owned_end, tail.samples.len());
    }

    #[test]
    fn finish_hands_over_the_tail_it_trimmed() {
        let mut segmenter = Segmenter::default();
        let mut audio = vec![0.2; 1_600];
        audio.extend(std::iter::repeat_n(0.001, 8_000));
        segmenter.push(&audio);
        let tail = segmenter.finish().unwrap();
        assert_eq!(tail.trimmed_tail, vec![0.001; 8_000]);

        let mut loud_to_the_end = Segmenter::default();
        loud_to_the_end.push(&[0.2; 1_600]);
        assert!(loud_to_the_end.finish().unwrap().trimmed_tail.is_empty());
    }

    /// A final segment of 2 s of loud audio whose trimmed tail is 2 048 quiet
    /// samples (four chunks) holding 1.0, 2.0, 3.0 and 4.0.
    fn segment_with_a_trimmed_tail() -> Segment {
        let mut samples = vec![0.2; 32_000];
        samples.extend(std::iter::repeat_n(0.0, PREVIEW_TAIL_SILENCE_SAMPLES));
        Segment {
            owned_start: 0,
            owned_end: samples.len(),
            samples,
            trimmed_tail: (0..4)
                .flat_map(|chunk| std::iter::repeat_n(chunk as f32 + 1.0, 512))
                .collect(),
        }
    }

    #[test]
    fn speech_in_the_trimmed_tail_ends_at_its_last_speech_chunk() {
        let segment = segment_with_a_trimmed_tail();
        // Chunks holding 1.0 and 2.0 are speech; 3.0 and 4.0 are room tone.
        let mut heard = Vec::new();
        let end = segment
            .speech_in_trimmed_tail(|chunk| {
                heard.push(chunk[0]);
                Ok::<f32, ()>(if chunk[0] == 1.0 || chunk[0] == 2.0 {
                    0.9
                } else {
                    0.1
                })
            })
            .unwrap();
        assert_eq!(end, 1_024);
        assert_eq!(
            heard.len(),
            31 + 4,
            "one second of kept audio is replayed first, then the tail"
        );
        assert!(heard[..31].iter().all(|sample| *sample == 0.2));
        assert_eq!(heard[31..], [1.0, 2.0, 3.0, 4.0]);

        let none = segment
            .speech_in_trimmed_tail(|_| Ok::<f32, ()>(0.1))
            .unwrap();
        assert_eq!(none, 0, "room tone stays trimmed");
        assert!(segment.speech_in_trimmed_tail(|_| Err(())).is_err());
    }

    #[test]
    fn a_part_chunk_at_the_end_of_the_tail_is_padded_and_counted_to_its_real_end() {
        let mut segment = segment_with_a_trimmed_tail();
        segment.trimmed_tail.truncate(700);
        let mut lengths = Vec::new();
        let end = segment
            .speech_in_trimmed_tail(|chunk| {
                lengths.push(chunk.len());
                Ok::<f32, ()>(0.9)
            })
            .unwrap();
        assert_eq!(end, 700);
        assert!(lengths.iter().all(|length| *length == 512));
    }

    #[test]
    fn a_segment_without_a_trimmed_tail_asks_nothing_of_the_voice_model() {
        let mut segment = segment_with_a_trimmed_tail();
        segment.trimmed_tail.clear();
        let end = segment
            .speech_in_trimmed_tail(|_| -> Result<f32, ()> { panic!("not asked") })
            .unwrap();
        assert_eq!(end, 0);
    }

    #[test]
    fn restoring_the_tail_puts_it_back_before_the_silent_runout() {
        let segment = segment_with_a_trimmed_tail();
        let restored = segment.restoring_tail(1_024);
        assert_eq!(
            restored.samples.len(),
            32_000 + 1_024 + PREVIEW_TAIL_SILENCE_SAMPLES
        );
        assert_eq!(&restored.samples[..32_000], &[0.2; 32_000][..]);
        assert_eq!(&restored.samples[32_000..32_512], &[1.0; 512][..]);
        assert_eq!(&restored.samples[32_512..33_024], &[2.0; 512][..]);
        assert!(
            restored.samples[33_024..]
                .iter()
                .all(|sample| *sample == 0.0)
        );
        assert_eq!(restored.owned_end, restored.samples.len());
        assert_eq!(restored.owned_start, segment.owned_start);
        assert_eq!(restored.trimmed_tail.len(), 1_024, "the rest stays out");

        assert_eq!(
            segment.restoring_tail(usize::MAX).samples.len(),
            32_000 + 2_048 + PREVIEW_TAIL_SILENCE_SAMPLES
        );
    }

    #[test]
    fn finish_keeps_a_quiet_take_that_never_crosses_room_tone() {
        let mut segmenter = Segmenter::default();
        assert!(segmenter.push(&[0.002; 501]).is_empty());
        let tail = segmenter.finish().unwrap();
        assert_eq!(&tail.samples[..501], &[0.002; 501]);
        assert_eq!(tail.samples.len(), 501 + PREVIEW_TAIL_SILENCE_SAMPLES);
    }

    #[test]
    fn preview_covers_all_pending_audio_and_leaves_segmentation_untouched() {
        let mut segmenter = Segmenter::default();
        assert!(segmenter.preview(PREVIEW_MAX_OWNED_SAMPLES).is_none());
        let audio: Vec<f32> = (0..24_000).map(|i| i as f32).collect();
        assert!(segmenter.push(&audio).is_empty());
        let preview = segmenter.preview(PREVIEW_MAX_OWNED_SAMPLES).unwrap();
        assert!(!preview.truncated);
        assert_eq!(preview.segment.owned_start, 0);
        assert_eq!(
            preview.segment.owned_end,
            24_000 + PREVIEW_TAIL_SILENCE_SAMPLES,
            "the silent run-out is part of the decoded span so the last word can finish"
        );
        assert_eq!(&preview.segment.samples[..24_000], &audio[..]);
        assert!(preview.segment.samples[24_000..].iter().all(|s| *s == 0.0));
        assert_eq!(segmenter.owned_pending(), 24_000);
        // The final audio is exactly what it would have been without the preview;
        // stop then appends the same silent run-out previews already use.
        let tail = segmenter.finish().unwrap();
        assert_eq!(&tail.samples[..24_000], &audio[..]);
        assert_eq!(tail.samples.len(), 24_000 + PREVIEW_TAIL_SILENCE_SAMPLES);
        assert_eq!(
            (tail.owned_start, tail.owned_end),
            (0, 24_000 + PREVIEW_TAIL_SILENCE_SAMPLES)
        );
    }

    #[test]
    fn preview_after_a_committed_segment_owns_only_the_new_tail() {
        let mut segmenter = Segmenter::default();
        let total = CORE_SAMPLES + CONTEXT_SAMPLES + 5_000;
        let audio: Vec<f32> = (0..total).map(|i| i as f32).collect();
        let committed = segmenter.push(&audio);
        assert_eq!(committed.len(), 1);
        let preview = segmenter.preview(PREVIEW_MAX_OWNED_SAMPLES).unwrap();
        assert!(!preview.truncated);
        assert_eq!(preview.segment.owned_start, CONTEXT_SAMPLES);
        assert_eq!(
            segmenter.owned_pending(),
            CONTEXT_SAMPLES + 5_000,
            "the encoder context after the commit plus the new audio"
        );
        assert_eq!(
            preview.segment.samples[preview.segment.owned_start], CORE_SAMPLES as f32,
            "owned preview audio starts with the first sample the committed segment did not own"
        );
        assert_eq!(
            preview.segment.samples[0],
            (CORE_SAMPLES - CONTEXT_SAMPLES) as f32,
            "preceded by the same left context a committed segment would see"
        );
    }

    #[test]
    fn long_preview_is_capped_to_the_newest_audio_with_context() {
        let mut segmenter = Segmenter::default();
        let total = PREVIEW_MAX_OWNED_SAMPLES + 40_000;
        let audio: Vec<f32> = (0..total).map(|i| i as f32).collect();
        assert!(
            segmenter.push(&audio).is_empty(),
            "still below one core span"
        );
        let preview = segmenter.preview(PREVIEW_MAX_OWNED_SAMPLES).unwrap();
        assert!(preview.truncated);
        assert_eq!(preview.segment.owned_start, CONTEXT_SAMPLES);
        assert_eq!(
            preview.segment.owned_end - preview.segment.owned_start,
            PREVIEW_MAX_OWNED_SAMPLES + PREVIEW_TAIL_SILENCE_SAMPLES
        );
        let last_audio = preview.segment.samples.len() - PREVIEW_TAIL_SILENCE_SAMPLES - 1;
        assert_eq!(preview.segment.samples[last_audio], (total - 1) as f32);
        assert_eq!(
            preview.segment.samples[preview.segment.owned_start],
            (total - PREVIEW_MAX_OWNED_SAMPLES) as f32
        );

        // With little audio before the window, the context shrinks to what exists.
        let mut short = Segmenter::default();
        short.push(&audio[..PREVIEW_MAX_OWNED_SAMPLES + 100]);
        let preview = short.preview(PREVIEW_MAX_OWNED_SAMPLES).unwrap();
        assert!(preview.truncated);
        assert_eq!(preview.segment.owned_start, 100);
    }

    #[test]
    fn cadence_waits_for_interval_and_minimum_audio() {
        let mut cadence = PreviewCadence::default();
        assert!(!cadence.observe(PREVIEW_INTERVAL_SAMPLES, PREVIEW_MIN_SAMPLES - 1));
        assert!(
            cadence.observe(0, PREVIEW_MIN_SAMPLES),
            "the interval was already reached; only the minimum was missing"
        );
        assert!(!cadence.observe(PREVIEW_INTERVAL_SAMPLES - 1, 100_000));
        assert!(cadence.observe(1, 100_000));
        // The count restarts from zero at each tick (no carry), so with 100 ms
        // chunks a tick lands on every fifth chunk.
        let mut ticks = 0;
        for _ in 0..100 {
            if cadence.observe(1_600, 100_000) {
                ticks += 1;
            }
        }
        let chunks_per_tick = PREVIEW_INTERVAL_SAMPLES.div_ceil(1_600);
        assert_eq!(chunks_per_tick, 5);
        assert_eq!(ticks, 100 / chunks_per_tick);
    }
}
