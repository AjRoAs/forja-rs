//! The connection from a browser, over WebSocket. Nothing here can wait: messages come when the
//! program gives way, and what it sends in a row leaves together when it does.

use crate::auth::{Meeting, Side, nonce};
use crate::client::Options;
use crate::link::{HEAD, Link, Shared, lock};
use crate::message::*;
use forja::{Error, Result};
use std::cell::{Cell, RefCell};
use std::collections::VecDeque;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::task::{Poll, Waker};
use wasm_bindgen::prelude::*;
use web_sys::{BinaryType, CloseEvent, MessageEvent, WebSocket};

#[cfg(target_feature = "atomics")]
compile_error!("a WebSocket belongs to one thread: build without atomics");

/// Devices need `Send + Sync`.
struct OneThread<T>(T);
// SAFETY: without atomics, checked above, a module has a single thread.
unsafe impl<T> Send for OneThread<T> {}
unsafe impl<T> Sync for OneThread<T> {}

#[derive(Default)]
struct Inbox {
    frames: VecDeque<Vec<u8>>,
    closed: Option<String>,
    waker: Option<Waker>,
    /// Who gets the frames once the server has let the program in.
    shared: Option<Arc<Shared>>,
}

impl Inbox {
    fn wake(&mut self) {
        if let Some(w) = self.waker.take() {
            w.wake();
        }
    }
}

struct Connection {
    socket: WebSocket,
    inbox: Rc<RefCell<Inbox>>,
    /// JavaScript calls them for as long as the socket has them.
    on_message: Closure<dyn FnMut(MessageEvent)>,
    on_close: Closure<dyn FnMut(CloseEvent)>,
}

impl Connection {
    fn open(url: &str) -> Result<Connection> {
        let bad = |_| Error::Device(format!("{url} is no address that this page can connect to"));
        let socket = WebSocket::new(url).map_err(bad)?;
        socket.set_binary_type(BinaryType::Arraybuffer);
        let inbox = Rc::new(RefCell::new(Inbox::default()));
        let (own, to) = (inbox.clone(), socket.clone());
        let on_message = Closure::new(move |e: MessageEvent| {
            let frame = js_sys::Uint8Array::new(&e.data()).to_vec();
            let shared = own.borrow().shared.clone();
            let Some(shared) = shared else {
                let mut inbox = own.borrow_mut();
                inbox.frames.push_back(frame);
                return inbox.wake();
            };
            if let Err(e) = shared.received(&frame) {
                shared.end(&format!("the server ended the connection: {e}"));
                let _ = to.close();
            }
        });
        let own = inbox.clone();
        let on_close = Closure::new(move |e: CloseEvent| {
            let why = format!("the connection to the server was lost (code {})", e.code());
            let shared = own.borrow().shared.clone();
            if let Some(shared) = shared {
                shared.end(&why);
            }
            let mut inbox = own.borrow_mut();
            inbox.closed.get_or_insert(why);
            inbox.wake();
        });
        socket.set_onmessage(Some(on_message.as_ref().unchecked_ref()));
        socket.set_onclose(Some(on_close.as_ref().unchecked_ref()));
        Ok(Connection {
            socket,
            inbox,
            on_message,
            on_close,
        })
    }

    fn send(&self, frame: &[u8]) -> Result<()> {
        let lost = |_| Error::Device("the connection to the server was lost".into());
        self.socket.send_with_u8_array(frame).map_err(lost)
    }

    async fn receive(&self, url: &str) -> Result<Vec<u8>> {
        std::future::poll_fn(|cx| {
            let mut inbox = self.inbox.borrow_mut();
            if let Some(frame) = inbox.frames.pop_front() {
                return Poll::Ready(Ok(frame));
            }
            if let Some(why) = &inbox.closed {
                // A browser does not tell a page which of them it was.
                let why = format!("no server at {url} that lets this page in: {why}");
                return Poll::Ready(Err(Error::Device(why)));
            }
            inbox.waker = Some(cx.waker().clone());
            Poll::Pending
        })
        .await
    }

    /// Until the server accepts the socket.
    async fn opened(&self, url: &str) -> Result<()> {
        let (inbox, socket) = (self.inbox.clone(), self.socket.clone());
        let on_open = Closure::<dyn FnMut()>::new(move || inbox.borrow_mut().wake());
        socket.set_onopen(Some(on_open.as_ref().unchecked_ref()));
        let opened = std::future::poll_fn(|cx| {
            let mut inbox = self.inbox.borrow_mut();
            if socket.ready_state() == WebSocket::OPEN {
                return Poll::Ready(Ok(()));
            }
            if let Some(why) = &inbox.closed {
                let why = format!("no server at {url} that lets this page in: {why}");
                return Poll::Ready(Err(Error::Device(why)));
            }
            inbox.waker = Some(cx.waker().clone());
            Poll::Pending
        })
        .await;
        socket.set_onopen(None);
        opened
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        self.socket.set_onmessage(None);
        self.socket.set_onclose(None);
        let _ = self.socket.close();
        let _ = (&self.on_message, &self.on_close);
    }
}

/// Gives up on a server that says nothing, unless it is dropped before.
struct Alarm {
    id: JsValue,
    _ring: Closure<dyn FnMut()>,
}

/// A function that pages and workers both have.
fn global(name: &str) -> Option<js_sys::Function> {
    js_sys::Reflect::get(&js_sys::global(), &name.into())
        .ok()?
        .dyn_into()
        .ok()
}

impl Alarm {
    fn set(inbox: &Rc<RefCell<Inbox>>, options: &Options) -> Alarm {
        let own = inbox.clone();
        let ring = Closure::<dyn FnMut()>::new(move || {
            let mut inbox = own.borrow_mut();
            inbox.closed.get_or_insert("it does not answer".into());
            inbox.wake();
        });
        let time = JsValue::from(options.patience.as_millis() as f64);
        let set =
            global("setTimeout").and_then(|f| f.call2(&JsValue::NULL, ring.as_ref(), &time).ok());
        Alarm {
            id: set.unwrap_or(JsValue::NULL),
            _ring: ring,
        }
    }
}

impl Drop for Alarm {
    fn drop(&mut self) {
        if let Some(f) = global("clearTimeout") {
            let _ = f.call1(&JsValue::NULL, &self.id);
        }
    }
}

pub struct Carrier(OneThread<Sender>);

struct Sender {
    connection: Rc<Connection>,
    /// Whether [`Sender::later`] is on its way.
    called: Rc<Cell<bool>>,
    later: Closure<dyn FnMut(JsValue)>,
}

impl Carrier {
    fn new(connection: Connection, shared: &Arc<Shared>) -> Carrier {
        let connection = Rc::new(connection);
        let called = Rc::new(Cell::new(false));
        let (own, flag, to) = (
            Arc::downgrade(shared),
            called.clone(),
            Rc::downgrade(&connection),
        );
        let later = Closure::new(move |_| {
            flag.set(false);
            if let (Some(shared), Some(to)) = (own.upgrade(), to.upgrade()) {
                drain(&shared, &to, 0);
            }
        });
        Carrier(OneThread(Sender {
            connection,
            called,
            later,
        }))
    }

    /// Full frames leave now, and the last one when the program gives way.
    pub fn offer(&self, shared: &Shared) {
        let Sender {
            connection,
            called,
            later,
        } = &self.0.0;
        drain(shared, connection, 1);
        if !called.replace(true) {
            // It runs before any message comes.
            let _ = js_sys::Promise::resolve(&JsValue::NULL).then(later);
        }
    }
    pub fn push(&self, shared: &Shared) {
        drain(shared, &self.0.0.connection, 0);
    }
    /// [`Connection`] does it when it goes, right after this.
    pub fn close(&self) {}
}

/// Sends what waits, except the last `keep` frames.
fn drain(shared: &Shared, to: &Connection, keep: usize) {
    loop {
        let frame = {
            let mut out = lock(&shared.out);
            if out.frames.len() <= keep {
                return;
            }
            let frame = out.frames.pop_front().expect("there are more");
            out.bytes -= frame.len() - HEAD;
            frame
        };
        if let Err(e) = to.send(&frame[HEAD..]) {
            return shared.end(&e.to_string());
        }
        shared
            .counters
            .sent
            .fetch_add(frame.len() as u64, Ordering::Relaxed);
    }
}

/// Connects and says hello, as `tcp::connect`.
pub async fn connect(url: &str, options: &Options) -> Result<(Link, Vec<Offer>, bool)> {
    let refused = |why: String| Error::Device(format!("{url} refused the connection: {why}"));
    let connection = Connection::open(url)?;
    let alarm = Alarm::set(&connection.inbox, options);
    connection.opened(url).await?;
    let client = nonce()?;
    let hello = Hello::New {
        version: VERSION,
        name: options.name.clone(),
        nonce: client,
    };
    connection.send(&encoded(&hello))?;
    let (server, token) = match decoded(&connection.receive(url).await?)? {
        Greeting::Challenge { nonce, token } => (nonce, token),
        Greeting::Refused { why } => return Err(refused(why)),
    };
    let meeting = Meeting {
        name: &options.name,
        client,
        server,
    };
    let mac = meeting.prove(options.proof_for(url, token)?, Side::Client);
    connection.send(&encoded(&Proof::Mac { mac }))?;
    let (devices, kernels) = match decoded(&connection.receive(url).await?)? {
        Welcome::Come {
            mac,
            devices,
            kernels,
            ..
        } => {
            options.check(url, &meeting, &mac)?;
            (devices, kernels)
        }
        Welcome::Refused { why } => return Err(refused(why)),
    };
    drop(alarm);
    let shared = Arc::new(Shared::new());
    connection.inbox.borrow_mut().shared = Some(shared.clone());
    let carrier = Carrier::new(connection, &shared);
    Ok((Link::new(shared, carrier, url, Vec::new()), devices, kernels))
}
