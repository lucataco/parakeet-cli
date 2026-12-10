use super::bias::{Bias, BiasCursor, Outcome};
use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::path::Path;

pub struct TdtDecoder {
    session: Session,
    vocab_size: usize,
    num_durations: usize,
    lstm_hidden: usize,
}

impl TdtDecoder {
    pub fn load(path: &Path, vocab_size: usize, verbose: bool) -> Result<Self> {
        let mut builder = Session::builder().map_err(|e| anyhow::anyhow!("{e}"))?;
        let session = builder
            .commit_from_file(path)
            .map_err(|e| anyhow::anyhow!("{e}"))
            .with_context(|| format!("Failed to load decoder model: {}", path.display()))?;

        if verbose {
            eprintln!("Decoder loaded (vocab_size={vocab_size}):");
            for input in session.inputs() {
                eprintln!("  input: {} {:?}", input.name(), input.dtype());
            }
            for output in session.outputs() {
                eprintln!("  output: {} {:?}", output.name(), output.dtype());
            }
        }

        Ok(Self {
            session,
            vocab_size,
            num_durations: 5,
            lstm_hidden: 640,
        })
    }

    pub fn decode_greedy(
        &mut self,
        encoder_output: &[f32],
        enc_shape: &[usize],
        encoded_length: i64,
        blank_id: usize,
    ) -> Result<Vec<usize>> {
        self.decode_greedy_window(
            encoder_output,
            enc_shape,
            encoded_length,
            blank_id,
            0..usize::MAX,
            None,
        )
    }

    /// Decodes the encoder frames and returns the pieces written at frames in
    /// `emission_range`. With a `bias`, the frames are decoded twice: once as
    /// the model reads them, then again favouring the vocabulary, with the
    /// first reading as the reference a favoured term is checked against.
    pub fn decode_greedy_window(
        &mut self,
        encoder_output: &[f32],
        enc_shape: &[usize],
        encoded_length: i64,
        blank_id: usize,
        emission_range: std::ops::Range<usize>,
        bias: Option<&Bias>,
    ) -> Result<Vec<usize>> {
        if enc_shape.len() != 3 {
            anyhow::bail!(
                "Encoder returned invalid shape {:?}; expected [batch, hidden_dim, time]",
                enc_shape
            );
        }
        if encoded_length < 0 {
            anyhow::bail!("Encoder returned negative encoded length: {encoded_length}");
        }

        let hidden_dim = enc_shape[1];
        let time_dim = enc_shape[2];

        let expected_len = hidden_dim
            .checked_mul(time_dim)
            .context("Encoder output shape overflowed while validating dimensions")?;
        if encoder_output.len() < expected_len {
            anyhow::bail!(
                "Encoder output buffer too small: got {}, expected at least {} for shape {:?}",
                encoder_output.len(),
                expected_len,
                enc_shape,
            );
        }

        let frames = Frames {
            encoder_output,
            hidden_dim,
            time_dim,
            steps: (encoded_length as usize).min(time_dim),
        };
        let mut written = self.greedy(&frames, blank_id, None)?;
        if let Some(bias) = bias {
            // A vocabulary must never cost the transcript: if the favoured
            // pass fails, the plain reading stands.
            match self.greedy(&frames, blank_id, Some(bias.cursor(&written))) {
                Ok(favoured) => written = favoured,
                Err(error) => {
                    eprintln!("Vocabulary pass failed; using the plain reading: {error:#}")
                }
            }
        }
        Ok(written
            .into_iter()
            .filter(|(frame, _)| emission_range.contains(frame))
            .map(|(_, piece)| piece)
            .collect())
    }

    /// One greedy pass. Returns every piece written with the frame it was
    /// written at.
    fn greedy(
        &mut self,
        frames: &Frames<'_>,
        blank_id: usize,
        mut cursor: Option<BiasCursor<'_>>,
    ) -> Result<Vec<(usize, usize)>> {
        let Frames {
            encoder_output,
            hidden_dim,
            time_dim,
            steps: max_steps,
        } = *frames;

        let mut written: Vec<(usize, usize)> = Vec::new();
        let mut position: usize = 0;
        let mut last_label: i32 = blank_id as i32;

        let state_len = 2 * self.lstm_hidden;
        let mut state1 = vec![0.0f32; state_len];
        let mut state2 = vec![0.0f32; state_len];

        // A failed vocabulary trial decodes its stretch a second time, so the
        // favoured pass may visit every frame twice.
        let max_iterations = max_steps * if cursor.is_some() { 20 } else { 10 };
        let mut iterations = 0;
        // The decoder as it was before the piece that opened a vocabulary trial.
        let mut checkpoint: Option<Checkpoint> = None;

        loop {
            while position < max_steps && iterations < max_iterations {
                iterations += 1;

                let mut enc_slice = vec![0.0f32; hidden_dim];
                for h in 0..hidden_dim {
                    enc_slice[h] = encoder_output[h * time_dim + position];
                }

                let enc_tensor = Tensor::from_array(([1usize, hidden_dim, 1], enc_slice))
                    .map_err(|e| anyhow::anyhow!("{e}"))?;

                let targets = Tensor::from_array(([1usize, 1], vec![last_label]))
                    .map_err(|e| anyhow::anyhow!("{e}"))?;

                let target_length = Tensor::from_array(([1usize], vec![1i32]))
                    .map_err(|e| anyhow::anyhow!("{e}"))?;

                let states1_tensor =
                    Tensor::from_array(([2usize, 1, self.lstm_hidden], state1.clone()))
                        .map_err(|e| anyhow::anyhow!("{e}"))?;

                let states2_tensor =
                    Tensor::from_array(([2usize, 1, self.lstm_hidden], state2.clone()))
                        .map_err(|e| anyhow::anyhow!("{e}"))?;

                let outputs = self
                    .session
                    .run(ort::inputs![
                        "encoder_outputs" => enc_tensor,
                        "targets" => targets,
                        "target_length" => target_length,
                        "input_states_1" => states1_tensor,
                        "input_states_2" => states2_tensor,
                    ])
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .context("Decoder inference failed")?;

                let (_logits_shape, logits_data) = outputs["outputs"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e}"))
                    .context("Failed to extract logits")?;

                let total = self.vocab_size + self.num_durations;
                if logits_data.len() < total {
                    anyhow::bail!(
                        "Decoder logits too small: got {}, expected at least {total}",
                        logits_data.len(),
                    );
                }
                let offset = logits_data.len() - total;
                let token_logits = &logits_data[offset..offset + self.vocab_size];
                let duration_logits = &logits_data[offset + self.vocab_size..];

                let (mut token_id, _) = argmax(token_logits);
                let (duration, _) = argmax(duration_logits);

                if token_id == blank_id {
                    position += duration.max(1);
                    let overdue = cursor
                        .as_mut()
                        .is_some_and(|cursor| cursor.waited(position) == Outcome::Rollback);
                    if overdue {
                        if let Some(saved) = checkpoint.take() {
                            saved.restore(
                                &mut position,
                                &mut last_label,
                                &mut state1,
                                &mut state2,
                                &mut written,
                            );
                        }
                    }
                    continue;
                }

                if let Some(cursor) = cursor.as_mut() {
                    let pick = cursor.pick(token_logits, token_id, position);
                    if pick.opens_trial {
                        checkpoint = Some(Checkpoint {
                            position,
                            last_label,
                            state1: state1.clone(),
                            state2: state2.clone(),
                            written: written.len(),
                        });
                    }
                    token_id = pick.piece;
                    if cursor.wrote(token_id, position) == Outcome::Rollback {
                        if let Some(saved) = checkpoint.take() {
                            saved.restore(
                                &mut position,
                                &mut last_label,
                                &mut state1,
                                &mut state2,
                                &mut written,
                            );
                        }
                        continue;
                    }
                }

                written.push((position, token_id));
                last_label = token_id as i32;

                let (_s1_shape, s1_data) = outputs["output_states_1"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                state1 = s1_data.to_vec();

                let (_s2_shape, s2_data) = outputs["output_states_2"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| anyhow::anyhow!("{e}"))?;
                state2 = s2_data.to_vec();

                position += duration;
            }

            // The audio ended inside a trial that cannot stand.
            let unfinished = iterations < max_iterations
                && cursor
                    .as_mut()
                    .is_some_and(|cursor| cursor.finish() == Outcome::Rollback);
            match checkpoint.take() {
                Some(saved) if unfinished => saved.restore(
                    &mut position,
                    &mut last_label,
                    &mut state1,
                    &mut state2,
                    &mut written,
                ),
                _ => break,
            }
        }

        anyhow::ensure!(
            position >= max_steps,
            "Decoder iteration limit reached; segment is incomplete"
        );
        Ok(written)
    }
}

/// The encoder output for one segment, `[hidden_dim, time_dim]` row-major.
#[derive(Clone, Copy)]
struct Frames<'a> {
    encoder_output: &'a [f32],
    hidden_dim: usize,
    time_dim: usize,
    /// Frames that hold audio; the rest is padding.
    steps: usize,
}

/// The decoder's state before a piece, to return to when a vocabulary trial
/// fails.
struct Checkpoint {
    position: usize,
    last_label: i32,
    state1: Vec<f32>,
    state2: Vec<f32>,
    written: usize,
}

impl Checkpoint {
    fn restore(
        self,
        position: &mut usize,
        last_label: &mut i32,
        state1: &mut Vec<f32>,
        state2: &mut Vec<f32>,
        written: &mut Vec<(usize, usize)>,
    ) {
        *position = self.position;
        *last_label = self.last_label;
        *state1 = self.state1;
        *state2 = self.state2;
        written.truncate(self.written);
    }
}

fn argmax(slice: &[f32]) -> (usize, f32) {
    let mut max_idx = 0;
    let mut max_val = f32::NEG_INFINITY;
    for (i, &v) in slice.iter().enumerate() {
        if v > max_val {
            max_val = v;
            max_idx = i;
        }
    }
    (max_idx, max_val)
}
