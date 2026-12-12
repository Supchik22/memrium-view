//! Live Text: the text in the picture, read on a worker thread (`memrium_vision::ocr`) once the picture has been on show a
//! moment, and selectable by dragging over it like text in a document; Ctrl+C copies what is selected.

use chebrium::app::Waker;
use chebrium::picture::Pic;
use memrium_vision::{cutout, ocr};
use std::collections::HashMap;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::Arc;

/// Pictures whose text is kept (the current one and the last few).
const KEEP: usize = 12;

struct Job {
    id: u64,
    rgba: Arc<Vec<u8>>,
    w: usize,
    h: usize,
}

enum Msg {
    Lines(u64, Vec<ocr::Line>),
    Failed(String),
}

/// A place in the text: a line, and a caret position on it (0 before its first character).
pub type Caret = (usize, usize);

pub struct LiveText {
    jobs: Option<Sender<Job>>,
    done: Option<Receiver<Msg>>,
    /// the text found, by picture
    found: HashMap<u64, Arc<Vec<ocr::Line>>>,
    order: Vec<u64>,
    asked: Option<u64>,
    pub failed: Option<String>,
    /// the selection: the picture, where it began and where it ends now
    pub sel: Option<(u64, Caret, Caret)>,
    /// a drag is choosing it
    pub selecting: bool,
}

impl LiveText {
    pub fn new() -> LiveText {
        LiveText { jobs: None, done: None, found: HashMap::new(), order: Vec::new(), asked: None, failed: None, sel: None, selecting: false }
    }

    /// Read the text of this picture (once).
    pub fn want(&mut self, pic: &Pic, waker: &Option<Waker>) {
        if self.found.contains_key(&pic.id) || self.asked == Some(pic.id) || self.failed.is_some() || !cutout::onnxruntime() {
            return;
        }
        self.asked = Some(pic.id);
        if self.jobs.is_none() {
            let (jtx, jrx) = channel::<Job>();
            let (dtx, drx) = channel::<Msg>();
            let waker = waker.clone();
            std::thread::Builder::new().name("ocr".into()).spawn(move || work(jrx, dtx, waker)).ok();
            self.jobs = Some(jtx);
            self.done = Some(drx);
        }
        let (px, w, h) = pic.pixels();
        let rgba = Arc::new(cutout::rgba_from_bgra_premul(px));
        if let Some(tx) = &self.jobs {
            let _ = tx.send(Job { id: pic.id, rgba, w, h });
        }
    }

    /// Take what the worker read.
    pub fn poll(&mut self) {
        let Some(rx) = &self.done else { return };
        while let Ok(m) = rx.try_recv() {
            match m {
                Msg::Lines(id, lines) => {
                    self.found.insert(id, Arc::new(lines));
                    self.order.retain(|o| *o != id);
                    self.order.push(id);
                    while self.order.len() > KEEP {
                        let old = self.order.remove(0);
                        self.found.remove(&old);
                    }
                }
                Msg::Failed(e) => self.failed = Some(e),
            }
        }
    }

    /// The text found in picture `id` (empty when there is none, None while it is being read).
    pub fn lines(&self, id: u64) -> Option<Arc<Vec<ocr::Line>>> {
        self.found.get(&id).cloned()
    }

    /// The caret under the picture point `p`, when it is on a line of text.
    pub fn hit(&self, id: u64, p: [f32; 2]) -> Option<Caret> {
        let lines = self.found.get(&id)?;
        lines.iter().enumerate().find(|(_, l)| {
            let pad = l.rect[3] * 0.15;
            p[0] >= l.rect[0] - pad && p[0] <= l.rect[0] + l.rect[2] + pad && p[1] >= l.rect[1] - pad && p[1] <= l.rect[1] + l.rect[3] + pad
        }).map(|(i, l)| (i, l.caret_at(p[0])))
    }

    /// The caret nearest to `p` (for a drag that wanders off the lines): on the line nearest in height, before all of
    /// a line that is right of the point, after all of one left of it.
    pub fn nearest(&self, id: u64, p: [f32; 2]) -> Option<Caret> {
        let lines = self.found.get(&id)?;
        let dist = |l: &ocr::Line| {
            let (y0, y1) = (l.rect[1], l.rect[1] + l.rect[3]);
            let dy = if p[1] < y0 { y0 - p[1] } else if p[1] > y1 { p[1] - y1 } else { 0.0 };
            let (x0, x1) = (l.rect[0], l.rect[0] + l.rect[2]);
            let dx = if p[0] < x0 { x0 - p[0] } else if p[0] > x1 { p[0] - x1 } else { 0.0 };
            dy * 4.0 + dx
        };
        let (i, l) = lines.iter().enumerate().min_by(|a, b| dist(a.1).total_cmp(&dist(b.1)))?;
        Some((i, l.caret_at(p[0])))
    }

    /// The selection, start first (in reading order).
    fn ordered(&self) -> Option<(u64, Caret, Caret)> {
        let (id, a, b) = self.sel?;
        Some(if a <= b { (id, a, b) } else { (id, b, a) })
    }

    /// The selected text: the lines' pieces joined by line breaks.
    pub fn selected(&self) -> Option<String> {
        let (id, a, b) = self.ordered()?;
        if a == b {
            return None;
        }
        let lines = self.found.get(&id)?;
        let mut out = Vec::new();
        for (i, line) in lines.iter().enumerate().take(b.0 + 1).skip(a.0) {
            let chars: Vec<char> = line.text.chars().collect();
            let from = if i == a.0 { a.1 } else { 0 }.min(chars.len());
            let to = if i == b.0 { b.1 } else { chars.len() }.min(chars.len());
            out.push(chars[from..to.max(from)].iter().collect::<String>());
        }
        Some(out.join("\n"))
    }

    /// The pieces of the lines the selection covers (picture px rectangles), to be lit.
    pub fn selected_rects(&self, id: u64) -> Vec<[f32; 4]> {
        let Some((sid, a, b)) = self.ordered() else { return Vec::new() };
        let Some(lines) = self.found.get(&id) else { return Vec::new() };
        if sid != id || a == b {
            return Vec::new();
        }
        let mut out = Vec::new();
        for (i, line) in lines.iter().enumerate().take(b.0 + 1).skip(a.0) {
            let n = line.spans.len();
            let from = if i == a.0 { a.1 } else { 0 }.min(n);
            let to = if i == b.0 { b.1 } else { n }.min(n);
            if to > from {
                let (x0, x1) = (line.spans[from][0], line.spans[to - 1][1]);
                out.push([x0, line.rect[1], x1 - x0, line.rect[3]]);
            }
        }
        out
    }

    /// All the text of picture `id`, line by line.
    pub fn all(&self, id: u64) -> Option<String> {
        let lines = self.found.get(&id)?;
        (!lines.is_empty()).then(|| lines.iter().map(|l| l.text.as_str()).collect::<Vec<_>>().join("\n"))
    }
}

/// The worker: loads (and first fetches) the models, reads each picture it is given (the newest when several wait).
fn work(jobs: Receiver<Job>, done: Sender<Msg>, waker: Option<Waker>) {
    let send = |m: Msg| {
        let _ = done.send(m);
        if let Some(w) = &waker {
            w.wake();
        }
    };
    let mut reader: Option<ocr::Reader> = None;
    while let Ok(mut job) = jobs.recv() {
        while let Ok(next) = jobs.try_recv() {
            job = next;
        }
        if reader.is_none() {
            if !ocr::models_present() {
                if let Err(e) = ocr::fetch_models() {
                    send(Msg::Failed(e));
                    return;
                }
            }
            match ocr::Reader::load(&ocr::model_dir()) {
                Ok(r) => reader = Some(r),
                Err(e) => {
                    send(Msg::Failed(e));
                    return;
                }
            }
        }
        let Some(r) = &reader else { return };
        match r.read(&job.rgba, job.w, job.h) {
            Ok(lines) => send(Msg::Lines(job.id, lines)),
            Err(e) => eprintln!("ocr: {e}"),
        }
    }
}
