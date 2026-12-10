//! Decode-time vocabulary bias for the greedy TDT decoder.
//!
//! A client names words it expects (product names, people, jargon). While
//! decoding, a piece that starts or continues one of them gets `boost` added
//! to its logit, so it wins when the model already found it nearly as likely
//! as its first choice.
//!
//! Greedy decoding cannot take a choice back, and a boosted piece that the
//! rest of the audio does not bear out would leave half a word in the text.
//! So a boosted choice opens a *trial*: the decoder keeps a checkpoint, and
//! the trial only stands if the whole term follows and ends at a word
//! boundary. Otherwise the decoder returns to the checkpoint and decodes that
//! stretch as it would have without the bias. The bias therefore either
//! writes a complete term or changes nothing.
//!
//! The bias never turns a blank into a piece: it re-ranks the pieces at frames
//! where the model emits one, so it cannot insert words into silence.
//!
//! A boosted piece changes what the model expects next, and it can then stay
//! silent through a neighbouring word ("no notion" read as "Notion"). Each
//! segment is therefore decoded plainly first, and a term only stands if it
//! is about as long as what the plain reading heard over the same frames.
//! The plain reading also keeps its letter case for the word after a term,
//! which the model otherwise tends to capitalise as if in a title.

use super::tokenizer::Tokenizer;
use std::collections::HashMap;

/// Logit bonus for a piece on a term's path, in nats. The "Vocabulary" section
/// of `docs/session-protocol.md` has the measurements behind it.
pub const DEFAULT_BOOST: f32 = 8.0;
/// How far behind the model's own choices a whole term may be, summed over its
/// boosted pieces, as a multiple of the boost. One piece may use the whole
/// boost; a term that needs most of it again and again is being forced onto
/// audio that says something else.
const TRIAL_BUDGET: f32 = 1.25;
/// Terms beyond this many are ignored, so a huge list cannot slow decoding.
pub const MAX_TERMS: usize = 256;
/// Longest term accepted, in characters.
pub const MAX_TERM_CHARS: usize = 80;
/// A term must have at least this share of the letters the plain reading
/// wrote over the same frames, or it has swallowed a neighbouring word.
const MIN_LETTERS_KEPT: (usize, usize) = (4, 5);
/// How many frames apart the two readings may place the same word.
const CASE_FRAME_SLACK: usize = 2;
/// Most encoder frames (80 ms each) between two pieces of one word in a trial.
/// The pieces of a word are spoken together. A boosted piece can also make the
/// model skip ahead to wherever the rest of the term sounds likely, leaving
/// the words in between unwritten; a gap this long is that, not one word.
const MAX_PIECE_GAP_FRAMES: usize = 5;
/// The same between the words of a term of several words (about 1 s).
const MAX_WORD_GAP_FRAMES: usize = 12;

const WORD_START: char = '▁';

/// A position inside a term: the characters written so far.
struct Node {
    /// The pieces that spell what can follow, and the position each reaches.
    children: Vec<(usize, u32)>,
    /// A term ends here.
    terminal: bool,
}

pub struct Bias {
    nodes: Vec<Node>,
    /// Per piece: whether it begins a new word or is punctuation, which is
    /// what must follow a term for it to have ended.
    boundary: Vec<bool>,
    /// Per piece: how many letters and digits it writes.
    letters: Vec<usize>,
    /// Per piece: a number shared by the pieces that differ from it only in
    /// letter case.
    folded: Vec<usize>,
    boost: f32,
    terms: usize,
}

impl Bias {
    /// Returns `None` when no term can be spelled in the model's pieces, so
    /// callers can skip the bias entirely.
    pub fn new(tokenizer: &Tokenizer, terms: &[String], boost: f32) -> Option<Self> {
        let pieces = Pieces::new(tokenizer);
        // First a trie over characters, shared by every way of cutting a term
        // into pieces. The model was not trained on these words and may reach
        // one through any of them.
        let mut letters = vec![Letters::default()];
        let mut spelled = 0;
        for term in terms.iter().take(MAX_TERMS) {
            let term = term.split_whitespace().collect::<Vec<_>>().join(" ");
            if term.is_empty() || term.chars().count() > MAX_TERM_CHARS {
                continue;
            }
            let mut added = false;
            for spelling in spellings(&term) {
                let marked = mark_words(&spelling);
                if !pieces.can_spell(&marked) {
                    continue;
                }
                let mut node = 0;
                for &letter in &marked {
                    node = match letters[node].next.get(&letter) {
                        Some(&next) => next,
                        None => {
                            let next = letters.len();
                            letters.push(Letters::default());
                            letters[node].next.insert(letter, next);
                            next
                        }
                    };
                }
                letters[node].terminal = true;
                added = true;
            }
            spelled += usize::from(added);
        }
        if spelled == 0 {
            return None;
        }
        // Then, from every character position, the pieces that spell what
        // follows it and where each one lands.
        let nodes = (0..letters.len())
            .map(|from| {
                let mut children = Vec::new();
                reach(&letters, &pieces, from, &mut String::new(), &mut children);
                Node {
                    children,
                    terminal: letters[from].terminal,
                }
            })
            .collect();
        Some(Self {
            nodes,
            boundary: pieces.boundary,
            letters: pieces.letters,
            folded: pieces.folded,
            boost,
            terms: spelled,
        })
    }

    /// How many of the given terms the model's pieces can spell.
    pub fn terms(&self) -> usize {
        self.terms
    }

    fn child(&self, node: u32, piece: usize) -> Option<u32> {
        self.nodes[node as usize]
            .children
            .iter()
            .find(|(candidate, _)| *candidate == piece)
            .map(|(_, next)| *next)
    }

    fn is_boundary(&self, piece: usize) -> bool {
        self.boundary.get(piece).copied().unwrap_or(true)
    }

    /// Whether two different pieces spell the same thing apart from case.
    fn differ_only_in_case(&self, one: usize, other: usize) -> bool {
        one != other
            && self
                .folded
                .get(one)
                .is_some_and(|fold| self.folded.get(other) == Some(fold))
    }

    /// A cursor for one segment. `plain` is the segment as the model reads it
    /// without the bias: each piece with the frame it was written at.
    pub fn cursor<'a>(&'a self, plain: &'a [(usize, usize)]) -> BiasCursor<'a> {
        BiasCursor {
            bias: self,
            plain,
            active: Vec::new(),
            trial: None,
            blocked_through: None,
        }
    }
}

/// The term as written, and capitalised when it starts lowercase, because the
/// model capitalises the first word of a sentence.
fn spellings(term: &str) -> Vec<String> {
    let mut all = vec![term.to_owned()];
    let mut chars = term.chars();
    if let Some(first) = chars.next() {
        if first.is_lowercase() {
            all.push(first.to_uppercase().chain(chars).collect());
        }
    }
    all
}

fn is_bare_mark(text: &str) -> bool {
    text.chars().eq(std::iter::once(WORD_START))
}

/// The term's characters with the word-start mark the model's pieces use.
fn mark_words(term: &str) -> Vec<char> {
    term.split_whitespace()
        .flat_map(|word| std::iter::once(WORD_START).chain(word.chars()))
        .collect()
}

#[derive(Default)]
struct Letters {
    next: HashMap<char, usize>,
    terminal: bool,
}

/// Every piece that spells a run of characters leading down from `from`.
fn reach(
    letters: &[Letters],
    pieces: &Pieces,
    from: usize,
    text: &mut String,
    found: &mut Vec<(usize, u32)>,
) {
    let mut next: Vec<(char, usize)> = letters[from]
        .next
        .iter()
        .map(|(&letter, &node)| (letter, node))
        .collect();
    next.sort_unstable();
    for (letter, node) in next {
        text.push(letter);
        // The bare word-start mark is a piece too, but it says nothing about
        // which word follows.
        if let Some(&piece) = pieces
            .ids
            .get(text.as_str())
            .filter(|_| !is_bare_mark(text))
        {
            found.push((piece, node as u32));
        }
        if text.chars().count() < pieces.longest {
            reach(letters, pieces, node, text, found);
        }
        text.pop();
    }
}

struct Pieces {
    ids: HashMap<String, usize>,
    longest: usize,
    boundary: Vec<bool>,
    letters: Vec<usize>,
    folded: Vec<usize>,
}

impl Pieces {
    fn new(tokenizer: &Tokenizer) -> Self {
        let mut ids = HashMap::new();
        let mut longest = 0;
        let mut boundary = vec![true; tokenizer.vocab_size()];
        let mut letters = vec![0; tokenizer.vocab_size()];
        let mut folded = vec![0; tokenizer.vocab_size()];
        let mut folds: HashMap<String, usize> = HashMap::new();
        for (id, piece) in tokenizer.pieces() {
            boundary[id] = piece.starts_with(WORD_START)
                || piece.is_empty()
                || !piece.chars().any(char::is_alphanumeric);
            let next = folds.len();
            folded[id] = *folds.entry(piece.to_lowercase()).or_insert(next);
            // Control symbols such as `<|en|>` are never part of a word.
            if piece.is_empty() || piece.starts_with('<') || id == tokenizer.blank_id {
                continue;
            }
            letters[id] = piece
                .chars()
                .filter(|letter| letter.is_alphanumeric())
                .count();
            longest = longest.max(piece.chars().count());
            ids.entry(piece.to_owned()).or_insert(id);
        }
        Self {
            ids,
            longest,
            boundary,
            letters,
            folded,
        }
    }

    /// Whether some sequence of pieces spells `marked` exactly.
    fn can_spell(&self, marked: &[char]) -> bool {
        let mut spellable = vec![false; marked.len() + 1];
        spellable[marked.len()] = true;
        for start in (0..marked.len()).rev() {
            let limit = (start + self.longest).min(marked.len());
            spellable[start] = (start + 1..=limit).any(|end| {
                spellable[end]
                    && self
                        .ids
                        .contains_key(&marked[start..end].iter().collect::<String>())
            });
        }
        !marked.is_empty() && spellable[0]
    }
}

struct Trial {
    node: u32,
    /// The term's last piece has been written; the next piece must begin a
    /// new word or be punctuation.
    complete: bool,
    opened_at: usize,
    /// What is left of the trial's budget.
    budget: f32,
    /// Letters and digits the trial has written.
    letters: usize,
    /// The frame the trial's newest piece was written at.
    last_piece_at: usize,
    saved_active: Vec<u32>,
}

/// What the decoder must do after writing a piece.
#[derive(Debug, PartialEq, Eq)]
pub enum Outcome {
    Continue,
    /// The trial failed: return to the checkpoint taken when it opened.
    Rollback,
}

/// The piece to write at an emitting frame.
#[derive(Debug, PartialEq, Eq)]
pub struct Pick {
    pub piece: usize,
    /// True when this choice opened a trial; the decoder must keep its state
    /// from before this piece as the checkpoint.
    pub opens_trial: bool,
}

pub struct BiasCursor<'a> {
    bias: &'a Bias,
    /// The segment as the model reads it without the bias.
    plain: &'a [(usize, usize)],
    /// Positions inside terms that the most recent pieces have reached,
    /// boosted or not.
    active: Vec<u32>,
    trial: Option<Trial>,
    /// No trial opens at or before this encoder frame: one already failed there.
    blocked_through: Option<usize>,
}

impl BiasCursor<'_> {
    /// Chooses the piece for a frame whose unbiased best piece is `best`
    /// (never blank). `position` is the encoder frame.
    pub fn pick(&mut self, logits: &[f32], best: usize, position: usize) -> Pick {
        let unbiased = Pick {
            piece: best,
            opens_trial: false,
        };
        if self.blocked_through.is_some_and(|last| position <= last) {
            return unbiased;
        }
        let bias = self.bias;
        // The likeliest piece on a term's path, and the position it continues.
        let mut winner: Option<(usize, f32, u32)> = None;
        let mut consider = |node: u32| {
            for &(piece, _) in &bias.nodes[node as usize].children {
                let Some(&logit) = logits.get(piece) else {
                    continue;
                };
                if winner.is_none_or(|(_, held, _)| logit > held) {
                    winner = Some((piece, logit, node));
                }
            }
        };
        match &self.trial {
            Some(trial) if trial.complete => {
                // The word after a term keeps the case the plain reading gave it.
                return Pick {
                    piece: self.plain_case(best, position),
                    opens_trial: false,
                };
            }
            Some(trial) => consider(trial.node),
            None => {
                // Terms already under way first, so a piece that both
                // continues one and starts another continues.
                for &node in &self.active {
                    consider(node);
                }
                consider(0);
            }
        }
        let Some((piece, logit, from)) = winner else {
            return unbiased;
        };
        let best_logit = logits.get(best).copied().unwrap_or(f32::INFINITY);
        let deficit = best_logit - logit;
        if piece == best || deficit >= bias.boost {
            return unbiased;
        }
        let opens_trial = match self.trial.as_mut() {
            Some(trial) => {
                if deficit > trial.budget {
                    return unbiased;
                }
                trial.budget -= deficit;
                false
            }
            None => {
                self.trial = Some(Trial {
                    node: from,
                    complete: false,
                    opened_at: position,
                    budget: bias.boost * TRIAL_BUDGET - deficit,
                    letters: 0,
                    last_piece_at: position,
                    saved_active: self.active.clone(),
                });
                true
            }
        };
        Pick { piece, opens_trial }
    }

    /// Records a written piece. `position` is the frame it was written at.
    pub fn wrote(&mut self, piece: usize, position: usize) -> Outcome {
        let bias = self.bias;
        if let Some(trial) = self.trial.as_mut() {
            if trial.complete {
                if !bias.is_boundary(piece) || !self.kept_what_was_heard(position, Some(piece)) {
                    return self.fail();
                }
                self.trial = None;
            } else {
                let allowed = if bias.is_boundary(piece) {
                    MAX_WORD_GAP_FRAMES
                } else {
                    MAX_PIECE_GAP_FRAMES
                };
                match bias.child(trial.node, piece) {
                    Some(next) if position.saturating_sub(trial.last_piece_at) <= allowed => {
                        trial.node = next;
                        trial.complete = bias.nodes[next as usize].terminal;
                        trial.last_piece_at = position;
                        trial.letters += bias.letters.get(piece).copied().unwrap_or(0);
                    }
                    _ => return self.fail(),
                }
            }
        }
        let mut reached: Vec<u32> = self
            .active
            .iter()
            .filter_map(|&node| bias.child(node, piece))
            .collect();
        if let Some(start) = bias.child(0, piece) {
            if !reached.contains(&start) {
                reached.push(start);
            }
        }
        self.active = reached;
        Outcome::Continue
    }

    /// Called when frames pass with nothing written; gives up on a trial
    /// whose next piece is overdue.
    pub fn waited(&mut self, position: usize) -> Outcome {
        match &self.trial {
            Some(trial)
                if !trial.complete
                    && position.saturating_sub(trial.last_piece_at) > MAX_WORD_GAP_FRAMES =>
            {
                self.fail()
            }
            _ => Outcome::Continue,
        }
    }

    /// Called when the audio ends. A trial whose term was never finished, or
    /// that swallowed what was heard, fails.
    pub fn finish(&mut self) -> Outcome {
        match &self.trial {
            Some(trial) if !trial.complete => self.fail(),
            Some(_) if !self.kept_what_was_heard(usize::MAX, None) => self.fail(),
            _ => {
                self.trial = None;
                Outcome::Continue
            }
        }
    }

    /// Whether the open trial wrote about as many letters as the plain reading
    /// did from the frame the trial opened at up to `end`. `next` is the piece
    /// written after the term; the plain reading may place that same piece a
    /// frame earlier, where it is not part of what the term replaced.
    fn kept_what_was_heard(&self, end: usize, next: Option<usize>) -> bool {
        let Some(trial) = &self.trial else {
            return true;
        };
        let mut span: Vec<usize> = self
            .plain
            .iter()
            .filter(|(frame, _)| (trial.opened_at..end).contains(frame))
            .map(|&(_, piece)| piece)
            .collect();
        if next.is_some() && span.last().copied() == next {
            span.pop();
        }
        let heard: usize = span
            .iter()
            .map(|&piece| self.bias.letters.get(piece).copied().unwrap_or(0))
            .sum();
        let (share, of) = MIN_LETTERS_KEPT;
        heard > 0 && trial.letters * of >= heard * share
    }

    /// `piece`, or the piece the plain reading wrote near `position` that
    /// differs from it only in letter case.
    fn plain_case(&self, piece: usize, position: usize) -> usize {
        if !self.bias.is_boundary(piece) {
            return piece;
        }
        self.plain
            .iter()
            .filter(|(frame, _)| frame.abs_diff(position) <= CASE_FRAME_SLACK)
            .map(|&(_, heard)| heard)
            .find(|&heard| self.bias.differ_only_in_case(piece, heard))
            .unwrap_or(piece)
    }

    fn fail(&mut self) -> Outcome {
        if let Some(trial) = self.trial.take() {
            self.active = trial.saved_active;
            self.blocked_through = Some(
                self.blocked_through
                    .map_or(trial.opened_at, |last| last.max(trial.opened_at)),
            );
        }
        Outcome::Rollback
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PIECES: [&str; 19] = [
        "<unk>", "▁Super", "ke", "et", "▁super", "▁keen", "▁on", "▁it", ".", "k", "e", "t", "▁Su",
        "per", "b", "▁is", "s", "▁On", "<blk>",
    ];
    const SUPER: usize = 1;
    const KE: usize = 2;
    const ET: usize = 3;
    const LOWER_SUPER: usize = 4;
    const KEEN: usize = 5;
    const ON: usize = 6;
    const IT: usize = 7;
    const DOT: usize = 8;
    const K: usize = 9;
    const E: usize = 10;
    const T: usize = 11;
    const SU: usize = 12;
    const PER: usize = 13;
    const S: usize = 16;
    const UPPER_ON: usize = 17;

    fn tokenizer() -> Tokenizer {
        Tokenizer::from_pieces(PIECES.iter().map(|piece| piece.to_string()).collect())
    }

    fn bias() -> Bias {
        Bias::new(&tokenizer(), &["Superkeet".into()], 4.0).unwrap()
    }

    /// Logits where `best` leads at 10.0 and each of `others` sits at its value.
    fn logits(best: usize, others: &[(usize, f32)]) -> Vec<f32> {
        let mut logits = vec![-20.0; PIECES.len()];
        logits[best] = 10.0;
        for &(piece, value) in others {
            logits[piece] = value;
        }
        logits
    }

    /// Opens a trial at frame 0 by boosting "▁Super" over "▁super".
    fn open_trial(cursor: &mut BiasCursor<'_>) {
        let pick = cursor.pick(&logits(LOWER_SUPER, &[(SUPER, 8.0)]), LOWER_SUPER, 0);
        assert_eq!(
            pick,
            Pick {
                piece: SUPER,
                opens_trial: true
            }
        );
    }

    fn writes(cursor: &mut BiasCursor<'_>, pieces: &[usize]) {
        for (frame, &piece) in pieces.iter().enumerate() {
            assert_eq!(cursor.wrote(piece, frame), Outcome::Continue);
        }
    }

    /// The plain reading "super keen" at frames 0 and 1, then `rest`.
    fn heard_super_keen(rest: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut plain = vec![(0, LOWER_SUPER), (1, KEEN)];
        plain.extend_from_slice(rest);
        plain
    }

    #[test]
    fn every_way_of_cutting_a_term_into_pieces_is_on_its_path() {
        let bias = bias();
        for spelling in [
            vec![SUPER, KE, ET],
            vec![SU, PER, K, E, E, T],
            vec![SUPER, K, E, ET],
        ] {
            let mut node = 0;
            for piece in spelling {
                node = bias.child(node, piece).expect("the piece is on the path");
            }
            assert!(bias.nodes[node as usize].terminal);
        }
        assert!(bias.child(0, KE).is_none(), "a term starts at a word start");
        assert!(bias.child(0, LOWER_SUPER).is_none(), "and in its own case");
    }

    #[test]
    fn unspellable_and_oversized_terms_are_skipped() {
        let tokenizer = tokenizer();
        assert!(Bias::new(&tokenizer, &["Zebra".into(), "  ".into()], 4.0).is_none());
        let long = "k".repeat(MAX_TERM_CHARS + 1);
        assert!(Bias::new(&tokenizer, &[long], 4.0).is_none());
        let bias = Bias::new(&tokenizer, &["Zebra".into(), "Superkeet".into()], 4.0).unwrap();
        assert_eq!(bias.terms(), 1);
    }

    #[test]
    fn terms_past_the_limit_are_ignored() {
        let mut terms = vec!["Zebra".to_string(); MAX_TERMS];
        terms.push("Superkeet".into());
        assert!(Bias::new(&tokenizer(), &terms, 4.0).is_none());
    }

    #[test]
    fn a_lowercase_term_is_also_offered_capitalised() {
        assert_eq!(spellings("superkeet"), ["superkeet", "Superkeet"]);
        assert_eq!(spellings("Superkeet"), ["Superkeet"]);
        let bias = Bias::new(&tokenizer(), &["superkeet".into()], 4.0).unwrap();
        assert!(bias.child(0, SUPER).is_some() && bias.child(0, LOWER_SUPER).is_some());
    }

    #[test]
    fn several_words_form_one_term() {
        let bias = Bias::new(&tokenizer(), &["super  keen".into()], 4.0).unwrap();
        let first = bias.child(0, LOWER_SUPER).unwrap();
        assert!(!bias.nodes[first as usize].terminal);
        let second = bias.child(first, KEEN).unwrap();
        assert!(bias.nodes[second as usize].terminal);
    }

    #[test]
    fn the_bare_word_start_mark_never_starts_a_term() {
        let mut pieces: Vec<String> = PIECES.iter().map(|piece| piece.to_string()).collect();
        let blank = pieces.pop().unwrap();
        pieces.extend(["▁".to_string(), "Super".to_string(), blank]);
        let bare_mark = PIECES.len() - 1;
        let bias = Bias::new(&Tokenizer::from_pieces(pieces), &["Superkeet".into()], 4.0).unwrap();
        assert!(bias.child(0, bare_mark).is_none());
        assert!(bias.child(0, SUPER).is_some());
    }

    #[test]
    fn a_piece_within_the_boost_wins_and_one_beyond_it_does_not() {
        let bias = bias();
        let mut cursor = bias.cursor(&[]);
        let near = logits(LOWER_SUPER, &[(SUPER, 6.5)]);
        assert_eq!(
            cursor.pick(&near, LOWER_SUPER, 0),
            Pick {
                piece: SUPER,
                opens_trial: true
            }
        );
        let mut cursor = bias.cursor(&[]);
        let far = logits(LOWER_SUPER, &[(SUPER, 6.0)]);
        assert_eq!(
            cursor.pick(&far, LOWER_SUPER, 0),
            Pick {
                piece: LOWER_SUPER,
                opens_trial: false
            }
        );
    }

    #[test]
    fn a_term_may_trail_the_model_by_only_so_much_in_all() {
        let bias = bias();
        let mut cursor = bias.cursor(&[]);
        // 3.5 of the budget of 5 goes on the first piece.
        let pick = cursor.pick(&logits(LOWER_SUPER, &[(SUPER, 6.5)]), LOWER_SUPER, 0);
        assert!(pick.opens_trial);
        assert_eq!(cursor.wrote(SUPER, 0), Outcome::Continue);
        // 3.0 more is within the boost for one piece, but past what is left.
        let pick = cursor.pick(&logits(KEEN, &[(KE, 7.0)]), KEEN, 1);
        assert_eq!(pick.piece, KEEN);
        assert_eq!(cursor.wrote(KEEN, 1), Outcome::Rollback);
    }

    #[test]
    fn a_term_the_model_writes_by_itself_needs_no_trial() {
        let bias = bias();
        let mut cursor = bias.cursor(&[]);
        for (frame, piece) in [SUPER, KE, ET, ON].into_iter().enumerate() {
            let pick = cursor.pick(&logits(piece, &[]), piece, frame);
            assert_eq!(
                pick,
                Pick {
                    piece,
                    opens_trial: false
                }
            );
            assert_eq!(cursor.wrote(piece, frame), Outcome::Continue);
        }
        assert_eq!(cursor.finish(), Outcome::Continue);
    }

    #[test]
    fn a_trial_stands_once_the_term_is_followed_by_a_new_word_or_punctuation() {
        let bias = bias();
        for after in [ON, DOT] {
            let plain = [(0, SUPER), (1, KEEN), (3, after)];
            let mut cursor = bias.cursor(&plain);
            assert_eq!(cursor.wrote(SUPER, 0), Outcome::Continue);
            // The model prefers "▁keen"; "ke" is close enough to boost.
            let pick = cursor.pick(&logits(KEEN, &[(KE, 7.0)]), KEEN, 1);
            assert_eq!(
                pick,
                Pick {
                    piece: KE,
                    opens_trial: true
                }
            );
            assert_eq!(cursor.wrote(KE, 1), Outcome::Continue);
            let pick = cursor.pick(&logits(ET, &[]), ET, 2);
            assert!(!pick.opens_trial);
            assert_eq!(cursor.wrote(ET, 2), Outcome::Continue);
            assert_eq!(cursor.wrote(after, 3), Outcome::Continue);
            assert_eq!(cursor.finish(), Outcome::Continue);
        }
    }

    #[test]
    fn a_trial_fails_when_the_term_does_not_follow() {
        let bias = bias();
        let mut cursor = bias.cursor(&[]);
        assert_eq!(cursor.wrote(SUPER, 0), Outcome::Continue);
        let pick = cursor.pick(&logits(KEEN, &[(KE, 7.0)]), KEEN, 1);
        assert!(pick.opens_trial);
        assert_eq!(cursor.wrote(KE, 1), Outcome::Continue);
        // Nothing that continues the term is near; the model moves on.
        let pick = cursor.pick(&logits(ON, &[]), ON, 2);
        assert_eq!(pick.piece, ON);
        assert_eq!(cursor.wrote(ON, 2), Outcome::Rollback);
        // Back at the checkpoint the same frame is decoded without the bias.
        let pick = cursor.pick(&logits(KEEN, &[(KE, 7.0)]), KEEN, 1);
        assert_eq!(
            pick,
            Pick {
                piece: KEEN,
                opens_trial: false
            }
        );
        // A later frame may try again.
        assert!(
            cursor
                .pick(&logits(KEEN, &[(KE, 7.0)]), KEEN, 2)
                .opens_trial
        );
    }

    #[test]
    fn a_term_that_runs_on_into_a_longer_word_fails() {
        let bias = bias();
        let plain = heard_super_keen(&[]);
        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE, ET]);
        assert_eq!(
            cursor.wrote(S, 3),
            Outcome::Rollback,
            "\"Superkeets\" is not the term"
        );
    }

    #[test]
    fn a_trial_left_open_at_the_end_of_the_audio_fails_unless_its_term_is_whole() {
        let bias = bias();
        let plain = heard_super_keen(&[]);
        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        assert_eq!(cursor.wrote(SUPER, 0), Outcome::Continue);
        assert_eq!(cursor.finish(), Outcome::Rollback);

        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE, ET]);
        assert_eq!(cursor.finish(), Outcome::Continue);
    }

    #[test]
    fn a_trial_whose_next_piece_is_overdue_is_abandoned() {
        let bias = bias();
        let mut cursor = bias.cursor(&[]);
        open_trial(&mut cursor);
        assert_eq!(cursor.wrote(SUPER, 0), Outcome::Continue);
        assert_eq!(cursor.waited(MAX_WORD_GAP_FRAMES), Outcome::Continue);
        assert_eq!(cursor.waited(MAX_WORD_GAP_FRAMES + 1), Outcome::Rollback);
    }

    #[test]
    fn the_pieces_of_one_word_must_be_spoken_together() {
        // A boosted first piece can make the model stay silent through the
        // words that follow until the rest of the term sounds likely.
        let bias = bias();
        let mut cursor = bias.cursor(&[]);
        open_trial(&mut cursor);
        assert_eq!(cursor.wrote(SUPER, 0), Outcome::Continue);
        assert_eq!(cursor.wrote(KE, MAX_PIECE_GAP_FRAMES), Outcome::Continue);
        assert_eq!(
            cursor.wrote(ET, 2 * MAX_PIECE_GAP_FRAMES + 1),
            Outcome::Rollback
        );

        let two_words = Bias::new(&tokenizer(), &["super keen".into()], 4.0).unwrap();
        let mut cursor = two_words.cursor(&[]);
        assert_eq!(cursor.wrote(LOWER_SUPER, 0), Outcome::Continue);
        assert!(
            cursor
                .pick(&logits(ON, &[(KEEN, 8.0)]), ON, MAX_WORD_GAP_FRAMES)
                .opens_trial
        );
        assert_eq!(
            cursor.wrote(KEEN, MAX_WORD_GAP_FRAMES),
            Outcome::Continue,
            "a pause between the words of a term is allowed"
        );
    }

    #[test]
    fn a_term_that_swallows_the_words_around_it_fails() {
        // Heard: "super keen on it." The boosted pieces lag behind the audio,
        // so the term's last piece lands where "it" was said and only the full
        // stop follows: "on it" would be lost.
        let bias = bias();
        let plain = heard_super_keen(&[(2, ON), (3, IT), (5, DOT)]);
        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        assert_eq!(cursor.wrote(SUPER, 0), Outcome::Continue);
        assert_eq!(cursor.wrote(KE, 1), Outcome::Continue);
        assert_eq!(cursor.wrote(ET, 4), Outcome::Continue);
        assert_eq!(cursor.wrote(DOT, 5), Outcome::Rollback);

        // The same term over just the words it replaces stands.
        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE]);
        assert_eq!(cursor.wrote(ET, 2), Outcome::Continue);
        assert_eq!(cursor.wrote(IT, 3), Outcome::Continue);
    }

    #[test]
    fn the_word_after_a_term_is_not_counted_as_swallowed_when_the_plain_reading_has_it_earlier() {
        let bias = bias();
        // The plain reading wrote "▁on" at frame 2; the favoured one at frame 3.
        let plain = heard_super_keen(&[(2, ON)]);
        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE, ET]);
        assert_eq!(cursor.wrote(ON, 3), Outcome::Continue);
    }

    #[test]
    fn a_term_over_frames_where_nothing_was_heard_fails() {
        let bias = bias();
        let mut cursor = bias.cursor(&[]);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE, ET]);
        assert_eq!(cursor.wrote(ON, 3), Outcome::Rollback);
    }

    #[test]
    fn the_word_after_a_term_keeps_the_case_of_the_plain_reading() {
        let bias = bias();
        // After a name the model tends to capitalise the next word.
        let plain = heard_super_keen(&[(4, ON)]);
        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE, ET]);
        let pick = cursor.pick(&logits(UPPER_ON, &[]), UPPER_ON, 3);
        assert_eq!(
            pick,
            Pick {
                piece: ON,
                opens_trial: false
            }
        );
        assert_eq!(cursor.wrote(ON, 3), Outcome::Continue);
        // Further on, the model's own case stands.
        assert_eq!(
            cursor.pick(&logits(UPPER_ON, &[]), UPPER_ON, 4).piece,
            UPPER_ON
        );

        // A different word is left alone, and so is the same word far away.
        let mut cursor = bias.cursor(&plain);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE, ET]);
        assert_eq!(cursor.pick(&logits(IT, &[]), IT, 3).piece, IT);
        let far = heard_super_keen(&[(3 + CASE_FRAME_SLACK + 1, ON)]);
        let mut cursor = bias.cursor(&far);
        open_trial(&mut cursor);
        writes(&mut cursor, &[SUPER, KE, ET]);
        assert_eq!(
            cursor.pick(&logits(UPPER_ON, &[]), UPPER_ON, 3).piece,
            UPPER_ON
        );
    }
}
