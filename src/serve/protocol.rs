use crate::{DAEMON_PROTOCOL_VERSION, segments::Tick, session_recognition::SessionResult};
use anyhow::Result;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{io::Write, time::Duration};
use tokio::io::{AsyncRead, AsyncReadExt};

/// Longest command accepted, newline excluded (64 KiB). A `start` may carry a
/// vocabulary; engines before v0.1.14 stopped at 4096 bytes.
pub(super) const MAX_COMMAND_BYTES: usize = 64 * 1024;

/// Abilities added without a protocol bump, named in every reply so a client
/// can tell whether this engine has them before relying on one.
pub(super) const FEATURES: [&str; 3] = ["vocabulary", "early_start", "capture_lost"];

#[derive(Deserialize, Debug, PartialEq)]
pub(super) struct Command {
    pub command: String,
    pub session_id: Option<String>,
    /// Protocol 2: ask `start` to stream interim `partial` events while the
    /// session records. Absent or false keeps protocol-1 output exactly.
    #[serde(default)]
    pub partials: bool,
    /// `stop` only: keep the microphone open after this session and give the
    /// audio heard until the next `start` to that session (v0.1.10+). The
    /// microphone closes if no `start` follows within a few seconds.
    #[serde(default)]
    pub keep_warm: bool,
    /// `start` only (v0.1.14+): words and names to favour while decoding this
    /// session. Absent or empty decodes exactly as before.
    #[serde(default)]
    pub vocabulary: Vec<String>,
}

impl Command {
    pub fn bare(command: &str) -> Self {
        Self {
            command: command.into(),
            session_id: None,
            partials: false,
            keep_warm: false,
            vocabulary: Vec::new(),
        }
    }
}

pub(super) fn parse_command(bytes: &[u8]) -> serde_json::Result<Command> {
    if bytes.first() == Some(&b'{') {
        serde_json::from_slice(bytes)
    } else {
        Ok(Command::bare(String::from_utf8_lossy(bytes).trim()))
    }
}

pub(super) async fn read_command(stream: &mut (impl AsyncRead + Unpin)) -> Result<Vec<u8>> {
    let mut bytes = Vec::new();
    loop {
        let byte = match tokio::time::timeout(Duration::from_secs(5), stream.read_u8()).await? {
            Ok(byte) => byte,
            Err(error)
                if error.kind() == std::io::ErrorKind::UnexpectedEof && !bytes.is_empty() =>
            {
                break;
            }
            Err(error) => return Err(error.into()),
        };
        if byte == b'\n' {
            break;
        }
        anyhow::ensure!(bytes.len() < MAX_COMMAND_BYTES, "Command is too large");
        bytes.push(byte);
    }
    Ok(bytes)
}

pub(super) fn acknowledged(state: &str, session_id: Option<&str>) -> Value {
    json!({"status": "ok", "state": state, "session_id": session_id,
        "protocol_version": DAEMON_PROTOCOL_VERSION, "features": FEATURES})
}

pub(super) fn error(message: impl std::fmt::Display) -> Value {
    json!({"status": "error", "message": message.to_string(),
        "protocol_version": DAEMON_PROTOCOL_VERSION, "features": FEATURES})
}

pub(super) fn session_started(session_id: &str) -> Value {
    json!({"type": "session_started", "session_id": session_id})
}

pub(super) fn transcribing(session_id: &str) -> Value {
    json!({"type": "transcribing", "session_id": session_id})
}

/// Interim text for a session that is still recording. `sequence` increases by
/// one per emitted partial so consumers can drop stale arrivals; `truncated`
/// means the preview window left out older uncommitted audio, so `text` may
/// skip a stretch between its committed prefix and its newest words.
/// `audio_ms` is how much of the recording the preview had heard.
pub(crate) fn partial(
    session_id: &str,
    text: &str,
    sequence: u64,
    truncated: bool,
    audio_ms: u64,
) -> Value {
    json!({"type": "partial", "session_id": session_id, "text": text,
        "sequence": sequence, "truncated": truncated, "audio_ms": audio_ms})
}

/// `decoded_samples` is how much of the recording the newest finished preview
/// decode had heard. When it reaches the end of the speech (`audio_ms` minus
/// `trailing_silence_ms`), the latest `partial` is the text of everything said
/// so far, and a client may act on it.
pub(crate) fn tick(session_id: &str, tick: Tick, decoded_samples: usize) -> Option<Value> {
    let silence = samples_to_ms(tick.trailing_silence_samples?);
    Some(json!({"type": "tick", "session_id": session_id,
        "audio_ms": samples_to_ms(tick.audio_samples),
        "trailing_silence_ms": silence,
        "decoded_ms": samples_to_ms(decoded_samples)}))
}

/// 16 kHz samples to whole milliseconds.
pub(crate) fn samples_to_ms(samples: usize) -> u64 {
    (samples as u64 * 1_000) / 16_000
}

/// Turns preview decodes into `partial` events, numbering them and skipping
/// repeats so an unchanged transcript never produces a new line.
#[derive(Default)]
pub(crate) struct PartialEmitter {
    sequence: u64,
    last: Option<(String, bool)>,
}

impl PartialEmitter {
    pub fn next(
        &mut self,
        session_id: &str,
        text: String,
        truncated: bool,
        audio_ms: u64,
    ) -> Option<Value> {
        if text.trim().is_empty() || self.last.as_ref() == Some(&(text.clone(), truncated)) {
            return None;
        }
        self.sequence += 1;
        let event = partial(session_id, &text, self.sequence, truncated, audio_ms);
        self.last = Some((text, truncated));
        Some(event)
    }
}

pub(crate) fn completion(result: &SessionResult, session_id: &str) -> Value {
    let failed =
        result.failed_segments > 0 || result.dropped_samples > 0 || result.message.is_some();
    let status = match (result.text.is_empty(), failed) {
        (false, false) => "ok",
        (false, true) => "partial",
        (true, false) => "empty",
        (true, true) => "error",
    };
    json!({"type": "complete", "session_id": session_id, "status": status,
        "text": result.text, "failed_segments": result.failed_segments,
        "dropped_samples": result.dropped_samples, "message": result.message,
        "capture_lost": result.capture_lost,
        "duration": result.duration, "inference_time": result.inference_time,
        "stages": {"vad": result.stages.vad, "mel": result.stages.mel,
            "encoder": result.stages.encoder, "decoder": result.stages.decoder}})
}

pub(super) fn capture_reply(result: &SessionResult, session_id: &str) -> Value {
    let mut value = completion(result, session_id);
    value["transcript_status"] = value["status"].clone();
    value["status"] = json!(if result.text.is_empty() && result.message.is_some() {
        "error"
    } else {
        "ok"
    });
    value["state"] = json!("idle");
    value
}

pub(super) fn emit(value: Value) {
    let stdout = std::io::stdout();
    let mut output = stdout.lock();
    if writeln!(output, "{value}")
        .and_then(|_| output.flush())
        .is_err()
    {
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::AsyncWriteExt;

    #[test]
    fn completion_status_and_capture_transport_status_are_distinct() {
        for (text, failed_segments, dropped_samples, message, expected) in [
            ("text", 0, 0, None, "ok"),
            ("", 0, 0, None, "empty"),
            ("text", 1, 0, None, "partial"),
            ("text", 0, 1, None, "partial"),
            ("", 1, 0, None, "error"),
            ("", 0, 1, None, "error"),
            ("", 0, 0, Some("capture failed"), "error"),
        ] {
            let result = SessionResult {
                text: text.into(),
                failed_segments,
                dropped_samples,
                message: message.map(str::to_owned),
                ..Default::default()
            };
            let event = completion(&result, "id");
            assert_eq!(event["status"], expected);
            assert_eq!(event["session_id"], "id");
            assert!(event.get("message").is_some());
            let reply = capture_reply(&result, "id");
            assert_eq!(reply["transcript_status"], expected);
            assert_eq!(
                reply["status"],
                if text.is_empty() && message.is_some() {
                    "error"
                } else {
                    "ok"
                }
            );
            assert_eq!(reply["state"], "idle");
        }
        assert_eq!(
            acknowledged("idle", None),
            json!({"status":"ok", "state":"idle", "session_id":null, "protocol_version":DAEMON_PROTOCOL_VERSION,
                "features":["vocabulary", "early_start", "capture_lost"]})
        );
        assert_eq!(error("invalid")["features"], json!(FEATURES));
        assert!(error("invalid").get("session_id").is_none());
    }

    #[test]
    fn completion_reports_each_recognition_stage() {
        let result = SessionResult {
            text: "text".into(),
            inference_time: 1.0,
            stages: crate::session_recognition::StageTimes {
                vad: 0.1,
                mel: 0.05,
                encoder: 0.7,
                decoder: 0.15,
            },
            ..Default::default()
        };
        let event = completion(&result, "id");
        assert_eq!(
            event["stages"],
            json!({"vad": 0.1, "mel": 0.05, "encoder": 0.7, "decoder": 0.15})
        );
        assert_eq!(event["inference_time"], 1.0);
    }

    #[tokio::test]
    async fn fragmented_unicode_and_eof_commands_preserve_framing() {
        let wire = "{\"command\":\"start\",\"session_id\":\"🦜中文\"}\n".as_bytes();
        let (mut writer, mut reader) = tokio::io::duplex(8);
        let send = async {
            for byte in wire {
                writer.write_all(&[*byte]).await.unwrap();
            }
        };
        let receive = read_command(&mut reader);
        let (_, result) = tokio::join!(send, receive);
        assert_eq!(
            parse_command(&result.unwrap())
                .unwrap()
                .session_id
                .as_deref(),
            Some("🦜中文")
        );
        let mut bare = &b"  status  "[..];
        assert_eq!(
            parse_command(&read_command(&mut bare).await.unwrap()).unwrap(),
            Command::bare("status")
        );
        assert!(parse_command(b"{invalid}").is_err());
        assert_eq!(parse_command(b" STATUS ").unwrap().command, "STATUS");
    }

    #[test]
    fn partials_are_opt_in_per_start_command() {
        let plain = parse_command(br#"{"command":"start","session_id":"a"}"#).unwrap();
        assert!(
            !plain.partials,
            "protocol-1 clients never asked and never receive partials"
        );
        let wanted =
            parse_command(br#"{"command":"start","session_id":"a","partials":true}"#).unwrap();
        assert!(wanted.partials);
        let declined = parse_command(br#"{"command":"start","partials":false}"#).unwrap();
        assert!(!declined.partials);
        assert!(!Command::bare("start").partials);
    }

    #[test]
    fn stop_can_ask_to_keep_the_microphone_warm() {
        let warm =
            parse_command(br#"{"command":"stop","session_id":"a","keep_warm":true}"#).unwrap();
        assert!(warm.keep_warm);
        assert!(!parse_command(br#"{"command":"stop"}"#).unwrap().keep_warm);
        assert!(!Command::bare("stop").keep_warm);
    }

    #[test]
    fn partial_events_are_numbered_deduplicated_and_never_empty() {
        let mut emitter = PartialEmitter::default();
        assert!(emitter.next("s", "".into(), false, 500).is_none());
        assert!(emitter.next("s", "   ".into(), false, 500).is_none());
        let first = emitter.next("s", "open the".into(), false, 500).unwrap();
        assert_eq!(first["type"], "partial");
        assert_eq!(first["session_id"], "s");
        assert_eq!(first["text"], "open the");
        assert_eq!(first["sequence"], 1);
        assert_eq!(first["truncated"], false);
        assert_eq!(first["audio_ms"], 500);
        assert!(
            emitter.next("s", "open the".into(), false, 500).is_none(),
            "unchanged text is not repeated"
        );
        let second = emitter
            .next("s", "open the notes".into(), false, 500)
            .unwrap();
        assert_eq!(second["sequence"], 2);
        let flagged = emitter
            .next("s", "open the notes".into(), true, 500)
            .unwrap();
        assert_eq!(flagged["sequence"], 3);
        assert_eq!(
            flagged["truncated"], true,
            "a change in the window flag is worth reporting"
        );
        assert_eq!(samples_to_ms(8_000), 500);
        assert!(
            !partial("s", "first\nsecond", 1, false, 0)
                .to_string()
                .contains('\n')
        );
    }

    #[test]
    fn tick_reports_audio_and_trailing_silence_in_milliseconds() {
        let event = tick(
            "s",
            Tick {
                audio_samples: 97_920,
                trailing_silence_samples: Some(11_840),
                preview: true,
            },
            88_000,
        );
        assert_eq!(
            event,
            Some(json!({"type": "tick", "session_id": "s", "audio_ms": 6_120,
                "trailing_silence_ms": 740, "decoded_ms": 5_500}))
        );
    }

    #[test]
    fn start_can_name_words_to_favour() {
        let plain = parse_command(br#"{"command":"start","session_id":"a"}"#).unwrap();
        assert!(plain.vocabulary.is_empty());
        let named = parse_command(
            br#"{"command":"start","session_id":"a","vocabulary":["Superkeet","Visual Studio Code"]}"#,
        )
        .unwrap();
        assert_eq!(named.vocabulary, ["Superkeet", "Visual Studio Code"]);
        assert!(Command::bare("start").vocabulary.is_empty());
    }

    #[test]
    fn completion_says_when_the_microphone_was_lost() {
        let lost = SessionResult {
            text: "what was heard".into(),
            message: Some("Audio capture disconnected".into()),
            capture_lost: true,
            ..Default::default()
        };
        let event = completion(&lost, "id");
        assert_eq!(event["capture_lost"], true);
        assert_eq!(event["status"], "partial");
        assert_eq!(
            completion(&SessionResult::default(), "id")["capture_lost"],
            false
        );
    }

    #[tokio::test]
    async fn command_limit_accepts_exactly_its_size_and_rejects_more() {
        let allowed = vec![b'x'; MAX_COMMAND_BYTES];
        assert_eq!(
            read_command(&mut allowed.as_slice()).await.unwrap().len(),
            MAX_COMMAND_BYTES
        );
        let oversized = vec![b'x'; MAX_COMMAND_BYTES + 1];
        assert!(read_command(&mut oversized.as_slice()).await.is_err());
        assert!(read_command(&mut &b""[..]).await.is_err());
    }
}
