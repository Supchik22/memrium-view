//! Alt + drag: lift the object under the pointer out of the picture and drag it to another program (a chat, a
//! document, the desktop); Alt + click copies it, Alt + Shift + click adds another object to the one lifted. While Alt
//! is held, the object under a resting pointer is outlined before any click. The models (MobileSAM, see
//! `memrium_vision::cutout`) run on a worker thread: it looks at a picture once (about a second), then answers each point
//! in a fraction of one.

use chebrium::app::{DragIcon, DragOut, Waker};
use chebrium::picture::Pic;
use memrium_vision::cutout::{self, Embedding, Segmenter, Selection};
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// How far the pointer goes, with the button down, before the lifted object is dragged away (logical px).
const DRAG_START: f32 = 6.0;
/// The quick copy shown while lifted is at most this big (picture px over the object's longer side).
const PREVIEW_SIDE: usize = 760;
/// The longest side of the dropped file (Telegram's stickers are 512 px).
const STICKER: u32 = 512;
/// The picture under the pointer while dragging: at most this big (logical px).
const ICON_SIDE: f32 = 220.0;

/// Bytes a worker fills in later; whoever needs them may wait.
#[derive(Clone, Default)]
pub struct Later(Arc<(Mutex<Option<Arc<Vec<u8>>>>, Condvar)>);

impl Later {
    fn put(&self, v: Vec<u8>) {
        let (m, c) = &*self.0;
        *m.lock().unwrap() = Some(Arc::new(v));
        c.notify_all();
    }

    pub fn get(&self) -> Option<Arc<Vec<u8>>> {
        self.0 .0.lock().unwrap().clone()
    }

    /// Wait (at most a minute) until the bytes are there.
    fn wait(&self) -> Option<Arc<Vec<u8>>> {
        let (m, c) = &*self.0;
        let g = m.lock().unwrap();
        let (g, _) = c.wait_timeout_while(g, std::time::Duration::from_secs(60), |v| v.is_none()).unwrap();
        g.clone()
    }
}

/// What the worker is doing about the models.
#[derive(Clone, PartialEq)]
pub enum Status {
    Idle,
    /// a short line for the pointer: downloading, loading, looking at the picture
    Busy(&'static str),
    Failed(String),
}

enum Job {
    Embed { id: u64, rgba: Arc<Vec<u8>>, w: usize, h: usize },
    /// outline what is under a resting pointer
    Hover { id: u64, at: [f32; 2], seq: u64 },
    /// lift what is under a press (`add`: together with what is lifted already)
    Select { id: u64, at: [f32; 2], press: u64, name: String, add: bool },
}

enum Done {
    Status(Status),
    Embedded(u64),
    Hover(Hover),
    /// nothing to outline at the spot asked about (seq)
    NoHover(u64),
    Lifted(Lifted),
    Nothing(u64),
}

/// The outline of the object under the resting pointer.
pub struct Hover {
    pub id: u64,
    seq: u64,
    /// a soft light along the object's edge (outside it), `pad` px of its own wider than the object on each side
    pub rim: Arc<Pic>,
    pub pad: f32,
    pub step: f32,
    /// the object's (not the rim's) top-left corner in picture px
    pub origin: [f32; 2],
    pub at: Instant,
}

/// An object (or several) lifted out of the picture.
pub struct Lifted {
    /// the picture it came from, and the press that lifted it
    pub id: u64,
    press: u64,
    /// a quick copy (every `step`-th pixel) and its soft white glow (`pad` preview px wider on each side)
    pub preview: Arc<Pic>,
    preview_rgba: image::RgbaImage,
    pub halo: Arc<Pic>,
    pub pad: f32,
    pub step: f32,
    /// the copy's top-left corner in picture px
    pub origin: [f32; 2],
    /// the object at full size, as PNG (filled in a moment after the preview)
    pub png: Later,
    /// the object as a sticker: lossless WebP of at most STICKER px a side (what is dropped as a file: Telegram sends
    /// a WebP like that as a sticker)
    sticker: Later,
    /// what the file is called when it is dropped as one
    name: String,
    pub at: Instant,
    /// how many objects it is
    pub count: usize,
}

impl Lifted {
    /// Is the picture point `p` (picture px) on the lifted object? (read from its quick copy)
    pub fn covers(&self, p: [f32; 2]) -> bool {
        let (x, y) = ((p[0] - self.origin[0]) / self.step, (p[1] - self.origin[1]) / self.step);
        if x < 0.0 || y < 0.0 {
            return false;
        }
        self.preview_rgba.get_pixel_checked(x as u32, y as u32).is_some_and(|px| px[3] > 40)
    }
}

struct Press {
    id: u64,
    n: u64,
    from: [f32; 2],
    moved: bool,
    released: bool,
    /// Alt + Shift: this press adds an object, it does not drag
    add: bool,
}

pub struct Lift {
    jobs: Option<Sender<Job>>,
    done: Option<Receiver<Done>>,
    pub status: Status,
    /// the picture the worker has looked at, and the one it was last asked to
    embedded: Option<u64>,
    asked: Option<u64>,
    /// the feature was used: from then on each picture shown is looked at ahead of time
    pub used: bool,
    press: Option<Press>,
    presses: u64,
    pub lifted: Option<Lifted>,
    /// the outline under the resting pointer, and the point last asked about
    pub hover: Option<Hover>,
    hover_asked: Option<(u64, [f32; 2])>,
    hover_seq: u64,
    /// the lifted object is being dragged (the desktop has the pointer)
    pub dragging: bool,
    /// a click (no drag): the object goes on the clipboard once its PNG is made
    pub copy_pending: bool,
}

impl Lift {
    pub fn new() -> Lift {
        Lift { jobs: None, done: None, status: Status::Idle, embedded: None, asked: None, used: false, press: None, presses: 0, lifted: None, hover: None, hover_asked: None, hover_seq: 0, dragging: false, copy_pending: false }
    }

    /// The worker, started the first time it is needed.
    fn worker(&mut self, waker: &Option<Waker>) -> &Sender<Job> {
        if self.jobs.is_none() {
            let (jtx, jrx) = channel::<Job>();
            let (dtx, drx) = channel::<Done>();
            let waker = waker.clone();
            std::thread::Builder::new()
                .name("cutout".into())
                .spawn(move || work(jrx, dtx, waker))
                .ok();
            self.jobs = Some(jtx);
            self.done = Some(drx);
        }
        self.jobs.as_ref().unwrap()
    }

    /// Take what the worker finished.
    pub fn poll(&mut self) {
        let Some(rx) = &self.done else { return };
        while let Ok(d) = rx.try_recv() {
            match d {
                Done::Status(s) => self.status = s,
                Done::Embedded(id) => {
                    self.embedded = Some(id);
                    self.status = Status::Idle;
                }
                Done::Hover(h) => {
                    if std::env::var_os("MEMRIUM_CUTOUT_DEBUG").is_some() {
                        eprintln!("lift: outline {} (now {}), {}x{} at {:?}", h.seq, self.hover_seq, h.rim.w, h.rim.h, h.origin);
                    }
                    // only the answer to the latest question
                    if h.seq == self.hover_seq {
                        self.hover = Some(h);
                    }
                }
                Done::NoHover(seq) => {
                    if seq == self.hover_seq {
                        self.hover = None;
                    }
                }
                Done::Lifted(l) => {
                    if let Some(pr) = self.press.as_ref().filter(|p| p.n == l.press) {
                        // let go before it was ready: a click, which copies (an added object only joins)
                        if pr.released {
                            self.copy_pending = !pr.add;
                            self.press = None;
                        }
                        self.hover = None;
                        self.lifted = Some(l);
                    }
                }
                Done::Nothing(press) => {
                    if self.press.as_ref().is_some_and(|p| p.n == press) {
                        self.press = None;
                    }
                }
            }
        }
    }

    /// Have the worker look at this picture (if it has not yet).
    pub fn prepare(&mut self, pic: &Pic, waker: &Option<Waker>) {
        if self.asked == Some(pic.id) {
            return;
        }
        self.asked = Some(pic.id);
        let (px, w, h) = pic.pixels();
        let rgba = Arc::new(cutout::rgba_from_bgra_premul(px));
        let id = pic.id;
        let _ = self.worker(waker).send(Job::Embed { id, rgba, w, h });
    }

    /// Is the picture `id` ready for a press to lift something at once?
    pub fn ready(&self, id: u64) -> bool {
        self.embedded == Some(id)
    }

    /// The pointer rests at `at` (picture px) with Alt held: outline what is there (once per spot).
    pub fn hover_at(&mut self, pic: &Pic, at: [f32; 2], waker: &Option<Waker>) {
        if !self.ready(pic.id) || self.press.is_some() || self.dragging {
            return;
        }
        // over what is lifted: nothing to outline
        if self.lifted.as_ref().is_some_and(|l| l.id == pic.id && l.covers(at)) {
            return;
        }
        if self.hover_asked.is_some_and(|(id, p)| id == pic.id && (p[0] - at[0]).hypot(p[1] - at[1]) < 3.0) {
            return;
        }
        self.hover_asked = Some((pic.id, at));
        if std::env::var_os("MEMRIUM_CUTOUT_DEBUG").is_some() {
            eprintln!("lift: outline asked at {at:?}");
        }
        self.hover_seq += 1;
        let seq = self.hover_seq;
        let _ = self.worker(waker).send(Job::Hover { id: pic.id, at, seq });
    }

    /// Alt is let go: the outline goes.
    pub fn unhover(&mut self) {
        if self.hover.is_some() && std::env::var_os("MEMRIUM_CUTOUT_DEBUG").is_some() {
            eprintln!("lift: outline dropped");
        }
        self.hover = None;
        self.hover_asked = None;
        self.hover_seq += 1;
    }

    /// Alt + press on the picture at `at` (picture px; `from` is the pointer, logical px). `add` (Shift held): the
    /// object there joins the one lifted. A plain press on what is lifted already takes it as it is (to drag it).
    pub fn press(&mut self, pic: &Pic, at: [f32; 2], from: [f32; 2], name: String, add: bool, waker: &Option<Waker>) {
        self.used = true;
        self.copy_pending = false;
        self.prepare(pic, waker);
        if !add {
            if let Some(l) = self.lifted.as_ref().filter(|l| l.id == pic.id && l.covers(at)) {
                self.press = Some(Press { id: pic.id, n: l.press, from, moved: false, released: false, add: false });
                return;
            }
        }
        let add = add && self.lifted.as_ref().is_some_and(|l| l.id == pic.id);
        if !add {
            self.lifted = None;
        }
        self.presses += 1;
        let n = self.presses;
        self.press = Some(Press { id: pic.id, n, from, moved: false, released: false, add });
        let _ = self.worker(waker).send(Job::Select { id: pic.id, at, press: n, name, add });
    }

    /// The pointer moved (logical px).
    pub fn motion(&mut self, p: [f32; 2]) {
        if let Some(pr) = &mut self.press {
            if !pr.add && (p[0] - pr.from[0]).hypot(p[1] - pr.from[1]) > DRAG_START {
                pr.moved = true;
            }
        }
    }

    /// The button came up without a drag: a click copies the object (when it is lifted already, or once it is); an
    /// added object only joins. True when the release was ours.
    pub fn release(&mut self) -> bool {
        let Some(pr) = &mut self.press else { return false };
        if self.lifted.as_ref().is_some_and(|l| l.press == pr.n) {
            self.copy_pending = !pr.add;
            self.press = None;
        } else {
            pr.released = true;
        }
        true
    }

    /// A press is down and nothing is lifted for it yet: the worker is at it.
    pub fn waiting(&self) -> bool {
        let Some(pr) = &self.press else { return false };
        !pr.released && !self.lifted.as_ref().is_some_and(|l| l.press == pr.n)
    }

    /// The picture a press is on, while it lasts.
    pub fn pressed_on(&self) -> Option<u64> {
        self.press.as_ref().map(|p| p.id)
    }

    /// Let it go (Esc, another picture).
    pub fn cancel(&mut self) {
        self.press = None;
        self.lifted = None;
        self.copy_pending = false;
        self.unhover();
    }

    /// The drag to hand to the desktop, when the lifted object has just been pulled away (`scale`: physical px per
    /// logical px; `k`: logical px per picture px on the screen; `pointer_pic`: the pointer in picture px).
    pub fn start_drag(&mut self, scale: f32, k: f32, pointer_pic: [f32; 2]) -> Option<DragOut> {
        let pr = self.press.as_ref()?;
        let l = self.lifted.as_ref()?;
        if !pr.moved || pr.released || pr.add || l.press != pr.n || self.dragging {
            return None;
        }
        self.dragging = true;
        self.press = None;
        // the icon: the object as it looks on the screen, no bigger than ICON_SIDE, the grabbed point under the pointer;
        // its buffer in whole device pixels per logical one (the desktop scales it down for a fractional screen)
        let bs = scale.ceil().max(1.0);
        let (pw, ph) = (l.preview_rgba.width() as f32 * l.step, l.preview_rgba.height() as f32 * l.step);
        let shown = (pw.max(ph) * k).max(1.0);
        let logical = shown.min(ICON_SIDE) / shown * k;
        let (iw, ih) = (((pw * logical * bs).round() as u32).max(1), ((ph * logical * bs).round() as u32).max(1));
        let pixels = image::imageops::resize(&l.preview_rgba, iw, ih, image::imageops::FilterType::Triangle);
        let hot = [((pointer_pic[0] - l.origin[0]) * logical) as i32, ((pointer_pic[1] - l.origin[1]) * logical) as i32];
        let size = [(iw as f32 / bs) as i32, (ih as f32 / bs) as i32];
        let icon = DragIcon { rgba: pixels.into_raw(), w: iw, h: ih, scale: bs as i32, hot: [hot[0].clamp(0, size[0]), hot[1].clamp(0, size[1])] };
        let png = l.png.clone();
        let sticker = l.sticker.clone();
        let name = l.name.clone();
        let offers: Vec<(String, Arc<dyn Fn() -> Vec<u8> + Send + Sync>)> = vec![
            ("image/png".into(), Arc::new(move || png.wait().map(|b| b.to_vec()).unwrap_or_default())),
            (
                "text/uri-list".into(),
                Arc::new(move || {
                    let Some(bytes) = sticker.wait() else { return Vec::new() };
                    match save_file(&name, &bytes) {
                        Some(path) => format!("{}\r\n", file_uri(&path)).into_bytes(),
                        None => Vec::new(),
                    }
                }),
            ),
        ];
        Some(DragOut { offers, icon: Some(icon) })
    }

    /// The desktop says the drag is over.
    pub fn drag_ended(&mut self) {
        self.dragging = false;
        self.lifted = None;
    }
}

/// The dropped object as a file, a WebP sticker (in the runtime directory: programs given a path read it from there).
fn save_file(name: &str, bytes: &[u8]) -> Option<PathBuf> {
    let base = std::env::var_os("XDG_RUNTIME_DIR").map(PathBuf::from).unwrap_or_else(std::env::temp_dir);
    let dir = base.join("memrium-cutouts");
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join(format!("{name}.webp"));
    std::fs::write(&path, bytes).ok()?;
    Some(path)
}

fn file_uri(p: &std::path::Path) -> String {
    let mut s = String::from("file://");
    for b in p.to_string_lossy().bytes() {
        if b.is_ascii_alphanumeric() || b"/-._~".contains(&b) {
            s.push(b as char);
        } else {
            s.push_str(&format!("%{b:02X}"));
        }
    }
    s
}

/// What the worker keeps between jobs.
#[derive(Default)]
struct Mind {
    seg: Option<Segmenter>,
    /// the picture looked at: its id, what the encoder made of it, its pixels
    current: Option<(u64, Arc<Embedding>, Arc<Vec<u8>>)>,
    /// the last outlined object (a press inside it lifts it at once)
    hovered: Option<Selection>,
    /// what is lifted now, and how many objects it is (an added object joins it)
    lifted: Option<(Selection, usize)>,
}

/// The worker: loads (and first fetches) the models, looks at pictures, outlines and lifts objects.
fn work(jobs: Receiver<Job>, done: Sender<Done>, waker: Option<Waker>) {
    let send = |d: Done| {
        let _ = done.send(d);
        if let Some(w) = &waker {
            w.wake();
        }
    };
    let mut mind = Mind::default();
    let mut queue: std::collections::VecDeque<Job> = Default::default();
    loop {
        if queue.is_empty() {
            match jobs.recv() {
                Ok(j) => queue.push_back(j),
                Err(_) => break,
            }
        }
        while let Ok(j) = jobs.try_recv() {
            queue.push_back(j);
        }
        // of several pictures (or resting spots) asked about in a row, only the last one matters
        let last_embed = queue.iter().rposition(|j| matches!(j, Job::Embed { .. }));
        let last_hover = queue.iter().rposition(|j| matches!(j, Job::Hover { .. }));
        let mut kept = std::collections::VecDeque::new();
        for (i, j) in queue.drain(..).enumerate() {
            match j {
                Job::Embed { .. } if Some(i) != last_embed => {}
                Job::Hover { .. } if Some(i) != last_hover => {}
                j => kept.push_back(j),
            }
        }
        queue = kept;
        // a press (or a picture) goes before an outline still waiting
        let next = queue.iter().position(|j| !matches!(j, Job::Hover { .. })).unwrap_or(0);
        if let Some(job) = queue.remove(next) {
            handle(&mut mind, job, &send);
        }
    }
}

fn handle(mind: &mut Mind, job: Job, send: &dyn Fn(Done)) {
    if mind.seg.is_none() {
        if !cutout::models_present() {
            send(Done::Status(Status::Busy("Downloading the object model…")));
            if let Err(e) = cutout::fetch_models() {
                send(Done::Status(Status::Failed(e)));
                return;
            }
        }
        send(Done::Status(Status::Busy("Getting ready…")));
        match Segmenter::load(&cutout::model_dir()) {
            Ok(s) => mind.seg = Some(s),
            Err(e) => {
                send(Done::Status(Status::Failed(e)));
                return;
            }
        }
    }
    let Some(s) = mind.seg.as_ref() else { return };
    match job {
        Job::Embed { id, rgba, w, h } => {
            if mind.current.as_ref().is_some_and(|c| c.0 == id) {
                send(Done::Embedded(id));
                return;
            }
            send(Done::Status(Status::Busy("Looking at the picture…")));
            match s.embed(&rgba, w, h) {
                Ok(e) => {
                    s.warm(&e);
                    mind.current = Some((id, Arc::new(e), rgba));
                    mind.hovered = None;
                    mind.lifted = None;
                    send(Done::Embedded(id));
                }
                Err(e) => send(Done::Status(Status::Failed(e))),
            }
        }
        Job::Hover { id, at, seq } => {
            let Some((_, emb, rgba)) = mind.current.clone().filter(|c| c.0 == id) else { return };
            // still on the object outlined last: the same outline
            if mind.hovered.as_ref().is_some_and(|h| h.contains(&emb, at)) {
                if let Some(h) = mind.hovered.clone() {
                    send_hover(&h, &emb, &rgba, id, seq, send);
                }
                return;
            }
            match s.select(&emb, at) {
                Ok(Some(sel)) => {
                    send_hover(&sel, &emb, &rgba, id, seq, send);
                    mind.hovered = Some(sel);
                }
                _ => {
                    mind.hovered = None;
                    send(Done::NoHover(seq));
                }
            }
        }
        Job::Select { id, at, press, name, add } => {
            let Some((_, emb, rgba)) = mind.current.clone().filter(|c| c.0 == id) else {
                send(Done::Nothing(press));
                return;
            };
            // what was outlined there already, or a fresh look
            let found = match mind.hovered.as_ref().filter(|h| h.contains(&emb, at)) {
                Some(h) => Some(h.clone()),
                None => s.select(&emb, at).ok().flatten(),
            };
            let Some(found) = found else {
                send(Done::Nothing(press));
                return;
            };
            let (sel, count) = match (add, mind.lifted.take()) {
                (true, Some((mut sel, n))) => {
                    sel.union(&found, &emb);
                    (sel, n + 1)
                }
                _ => (found, 1),
            };
            mind.lifted = Some((sel.clone(), count));
            lift_out(sel, count, emb, rgba, id, press, name, send);
        }
    }
}

/// The outline of an object, sent for the resting pointer.
fn send_hover(sel: &Selection, emb: &Embedding, rgba: &[u8], id: u64, seq: u64, send: &dyn Fn(Done)) {
    let b = sel.bounds(emb);
    let step = ((b[2].max(b[3]) as usize) / PREVIEW_SIDE).max(1);
    if let Some(small) = sel.render(emb, rgba, step) {
        let (rim, pad) = glow(&small.image, true);
        let rim = Arc::new(Pic::from_rgba(rim.width(), rim.height(), rim.as_raw()));
        send(Done::Hover(Hover { id, seq, rim, pad, step: step as f32, origin: [small.origin[0] as f32, small.origin[1] as f32], at: Instant::now() }));
    }
}

/// Make the lifted object's pictures and send them: the quick copy and its glow at once, the full-size PNG and the
/// sticker while it is being dragged.
#[allow(clippy::too_many_arguments)]
fn lift_out(sel: Selection, count: usize, emb: Arc<Embedding>, rgba: Arc<Vec<u8>>, id: u64, press: u64, name: String, send: &dyn Fn(Done)) {
    let b = sel.bounds(&emb);
    let step = ((b[2].max(b[3]) as usize) / PREVIEW_SIDE).max(1);
    let Some(small) = sel.render(&emb, &rgba, step) else {
        send(Done::Nothing(press));
        return;
    };
    let (halo, pad) = glow(&small.image, false);
    let (png, sticker) = (Later::default(), Later::default());
    let preview = Arc::new(Pic::from_rgba(small.image.width(), small.image.height(), small.image.as_raw()));
    let halo = Arc::new(Pic::from_rgba(halo.width(), halo.height(), halo.as_raw()));
    send(Done::Lifted(Lifted { id, press, preview, preview_rgba: small.image, halo, pad, step: step as f32, origin: [small.origin[0] as f32, small.origin[1] as f32], png: png.clone(), sticker: sticker.clone(), name, at: Instant::now(), count }));
    // the full-size object, for the drop or the clipboard, while it is being dragged: on a thread of its own (a big
    // picture takes seconds), so the worker is free for the next outline or press
    std::thread::spawn(move || {
        let full = sel.render(&emb, &rgba, 1);
        let bytes = full.as_ref().and_then(|full| {
            let mut out = Vec::new();
            let enc = image::codecs::png::PngEncoder::new_with_quality(std::io::Cursor::new(&mut out), image::codecs::png::CompressionType::Fast, image::codecs::png::FilterType::Adaptive);
            full.image.write_with_encoder(enc).ok().map(|_| out)
        });
        png.put(bytes.unwrap_or_default());
        sticker.put(full.and_then(|f| sticker_webp(&f.image)).unwrap_or_default());
    });
}

/// The object as a sticker: scaled to fit STICKER px (never up), lossless WebP with its transparency.
fn sticker_webp(img: &image::RgbaImage) -> Option<Vec<u8>> {
    let (w, h) = (img.width(), img.height());
    let k = (STICKER as f32 / w.max(h) as f32).min(1.0);
    let small = if k < 1.0 { image::imageops::resize(img, ((w as f32 * k).round() as u32).max(1), ((h as f32 * k).round() as u32).max(1), image::imageops::FilterType::Lanczos3) } else { img.clone() };
    let mut out = Vec::new();
    small.write_with_encoder(image::codecs::webp::WebPEncoder::new_lossless(&mut out)).ok()?;
    Some(out)
}

/// A soft white glow round the object's shape, `pad` px wider on each side: under the lifted object (`rim` false), or
/// only outside its edge, the outline shown before a click (`rim` true).
fn glow(img: &image::RgbaImage, rim: bool) -> (image::RgbaImage, f32) {
    let pad = ((img.width().max(img.height()) as f32) * 0.03).clamp(6.0, 18.0) as u32;
    let (w, h) = (img.width() + 2 * pad, img.height() + 2 * pad);
    let mut a = image::GrayImage::new(w, h);
    for (x, y, p) in img.enumerate_pixels() {
        a.put_pixel(x + pad, y + pad, image::Luma([p[3]]));
    }
    let soft = image::imageops::blur(&a, pad as f32 / if rim { 3.0 } else { 2.5 });
    let mut out = image::RgbaImage::new(w, h);
    for (x, y, p) in soft.enumerate_pixels() {
        let inner = a.get_pixel(x, y)[0] as f32 / 255.0;
        let b = p[0] as f32 / 255.0;
        if rim {
            // the outline, outside the edge only: a thin bright line right at it over a soft shade further out, so it
            // reads on a white sky as well as on a dark coat
            let out_of = 1.0 - inner;
            let light = ((b - 0.10) * 2.6).clamp(0.0, 1.0) * out_of;
            let shade = (b * 1.4).min(0.6) * out_of;
            let alpha = light + shade * (1.0 - light);
            let c = if alpha > 0.0 { (255.0 * light / alpha).round() as u8 } else { 0 };
            out.put_pixel(x, y, image::Rgba([c, c, c, (alpha * 255.0).round() as u8]));
        } else {
            out.put_pixel(x, y, image::Rgba([255, 255, 255, (b * 1.6 * 255.0).min(255.0) as u8]));
        }
    }
    (out, pad as f32)
}
