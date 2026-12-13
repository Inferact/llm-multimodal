//! The fetch retries and the parallel-fetch limit of the media connector: a
//! fetch that fails with a timeout or a connection error (a connection reset
//! before the origin's answer, or a body cut before its declared length,
//! among them) is retried up to `fetch_retries` times, each attempt under
//! the full fetch budget; a status the origin answered is never retried; and
//! at most `max_concurrent_fetches` fetches by URL run at once over every
//! request a connector serves.
#![allow(clippy::expect_used, clippy::print_stderr)]

use std::{
    error::Error,
    io::{self, Read, Write},
    net::{TcpListener, TcpStream},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
    thread,
    time::Duration,
};

use base64::{engine::general_purpose::STANDARD as BASE64_STANDARD, Engine};
use llm_multimodal::{
    AsyncMultiModalTracker, FetchOutcome, FetchReport, ImageFetchConfig, MediaConnector,
    MediaConnectorConfig, MediaConnectorError, MediaContentPart, MediaSource, Modality,
};
use socket2::SockRef;

use crate::common;

const TINY_PNG_B64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==";

fn tiny_png() -> Vec<u8> {
    BASE64_STANDARD.decode(TINY_PNG_B64).expect("png")
}

fn ok_response(body: &[u8]) -> Vec<u8> {
    let mut response = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n",
        body.len()
    )
    .into_bytes();
    response.extend_from_slice(body);
    response
}

/// A connector over `config` that may fetch from these tests' loopback
/// origins (the address policy refuses them unless private media hosts are
/// allowed).
fn connector(config: MediaConnectorConfig) -> MediaConnector {
    MediaConnector::new(
        common::http_client_builder().no_proxy(),
        MediaConnectorConfig {
            allow_private_hosts: true,
            ..config
        },
    )
    .expect("media connector")
}

/// An origin that stalls its first connection past any fetch budget and
/// answers the tiny PNG to every connection after it; the counter is the
/// requests it saw.
fn serve_stall_then_png() -> (String, Arc<AtomicUsize>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&hits);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let seen = Arc::clone(&seen);
            // A thread per connection: the stall of the first must not hold
            // the retry's connection waiting to be accepted.
            thread::spawn(move || {
                common::read_head(&mut stream);
                let n = seen.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    thread::sleep(Duration::from_secs(30));
                    return;
                }
                let _ = stream.write_all(&ok_response(&tiny_png()));
                let _ = stream.flush();
            });
        }
    });
    (format!("http://127.0.0.1:{port}/stall.png"), hits)
}

/// A fetch that times out once is retried under `fetch_retries = 1` and
/// succeeds on the retry, and the report names both attempts.
#[tokio::test]
async fn a_timed_out_fetch_is_retried_once() {
    let (url, hits) = serve_stall_then_png();
    let connector = connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(1),
        fetch_retries: 1,
        fetch_retry_backoff: Duration::from_millis(1),
        ..MediaConnectorConfig::default()
    });
    static REPORTS: Mutex<Vec<FetchReport>> = Mutex::new(Vec::new());
    fn observe(_label: &str, report: &FetchReport) {
        REPORTS.lock().expect("reports").push(*report);
    }
    let mut tracker = AsyncMultiModalTracker::new(Arc::new(connector))
        .with_fetch_observer(Arc::from("m"), observe);
    tracker
        .push_part(MediaContentPart::ImageUrl {
            url,
            detail: None,
            uuid: None,
            max_long_side_pixel: None,
        })
        .expect("a part");
    tracker
        .finalize()
        .await
        .expect("the retry fetches the image");
    assert_eq!(hits.load(Ordering::SeqCst), 2, "a stall, then the retry");
    let reports = REPORTS.lock().expect("reports");
    let report = reports
        .iter()
        .find(|report| report.outcome == FetchOutcome::Ok);
    assert_eq!(report.expect("the fetch").attempts, 2);
}

/// A status the origin answered is never retried: the fetch of a 404 fails
/// at once, whatever `fetch_retries` allows.
#[tokio::test]
async fn a_status_error_is_never_retried() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    let hits = Arc::new(AtomicUsize::new(0));
    let seen = Arc::clone(&hits);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            common::read_head(&mut stream);
            seen.fetch_add(1, Ordering::SeqCst);
            let _ = stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Type: text/plain\r\nContent-Length: 7\r\n\
                  Connection: close\r\n\r\nmissing",
            );
            let _ = stream.flush();
        }
    });
    let connector = connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(5),
        fetch_retries: 3,
        fetch_retry_backoff: Duration::from_millis(1),
        ..MediaConnectorConfig::default()
    });
    let error = connector
        .fetch_image(
            MediaSource::Url(format!("http://127.0.0.1:{port}/missing.png")),
            ImageFetchConfig::default(),
        )
        .await
        .expect_err("a 404 fails");
    assert!(error.to_string().contains("404"), "{error}");
    assert_eq!(hits.load(Ordering::SeqCst), 1, "no retry of a status");
}

/// Without retries the first timeout fails the fetch, as before.
#[tokio::test]
async fn without_retries_the_first_timeout_fails() {
    let (url, hits) = serve_stall_then_png();
    let connector = connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(1),
        ..MediaConnectorConfig::default()
    });
    let error = connector
        .fetch_image(MediaSource::Url(url.clone()), ImageFetchConfig::default())
        .await
        .expect_err("the stall runs out the budget");
    let message = error.to_string();
    assert!(
        message.contains(&url) && message.contains("timed out after 1s"),
        "{message}"
    );
    assert_eq!(hits.load(Ordering::SeqCst), 1, "no retry is configured");
}

/// How a scripted origin answers one request.
#[derive(Clone, Copy)]
enum Answer {
    /// The tiny PNG, the connection left open for the client's next request.
    Png,
    /// No answer: the connection is reset once the request is read.
    Reset,
    /// The head of the tiny PNG's answer and half its body, then the
    /// connection closes, short of the length the head declared.
    CutBody,
}

/// What a scripted origin saw: its requests, and the connections they came
/// over.
struct Seen {
    requests: AtomicUsize,
    connections: AtomicUsize,
}

/// Reads one request's head off `stream`; `false` when the client closed
/// the connection instead of sending one.
fn read_request(stream: &mut TcpStream) -> bool {
    let mut head = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let read = stream.read(&mut buf).unwrap_or(0);
        if read == 0 {
            return false;
        }
        head.extend_from_slice(&buf[..read]);
        if head.windows(4).any(|window| window == b"\r\n\r\n") {
            return true;
        }
    }
}

/// An origin that answers its requests by `script`, in the order they
/// arrive over all its connections, and the tiny PNG to every request past
/// the script's end. A connection serves requests until an answer ends it
/// or the client closes it.
fn serve_scripted(script: &'static [Answer]) -> (String, Arc<Seen>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    let seen = Arc::new(Seen {
        requests: AtomicUsize::new(0),
        connections: AtomicUsize::new(0),
    });
    let origin = Arc::clone(&seen);
    thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { break };
            let seen = Arc::clone(&origin);
            seen.connections.fetch_add(1, Ordering::SeqCst);
            thread::spawn(move || {
                let png = tiny_png();
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\n\r\n",
                    png.len()
                );
                while read_request(&mut stream) {
                    let n = seen.requests.fetch_add(1, Ordering::SeqCst);
                    match script.get(n).copied().unwrap_or(Answer::Png) {
                        Answer::Png => {
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(&png);
                            let _ = stream.flush();
                        }
                        Answer::Reset => {
                            // A linger of zero makes the close a reset (RST)
                            // where it would be an orderly end (FIN).
                            SockRef::from(&stream)
                                .set_linger(Some(Duration::ZERO))
                                .expect("linger");
                            return;
                        }
                        Answer::CutBody => {
                            let _ = stream.write_all(head.as_bytes());
                            let _ = stream.write_all(&png[..png.len() / 2]);
                            let _ = stream.flush();
                            return;
                        }
                    }
                }
            });
        }
    });
    (format!("http://127.0.0.1:{port}/scripted.png"), seen)
}

/// A connector for the scripted origin with `fetch_retries` retries.
fn connector_with_retries(fetch_retries: u32) -> MediaConnector {
    connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(5),
        fetch_retries,
        fetch_retry_backoff: Duration::from_millis(1),
        ..MediaConnectorConfig::default()
    })
}

/// The HTTP client's error under a failed fetch.
fn http_error(error: &MediaConnectorError) -> &reqwest::Error {
    match error {
        MediaConnectorError::Http(http) => http,
        other => panic!("not the HTTP client's error: {other}"),
    }
}

/// Whether a reset of the connection is somewhere under `error`.
fn is_connection_reset(error: &(dyn Error + 'static)) -> bool {
    let mut cause = Some(error);
    while let Some(error) = cause {
        if error
            .downcast_ref::<io::Error>()
            .is_some_and(|io| io.kind() == io::ErrorKind::ConnectionReset)
        {
            return true;
        }
        cause = error.source();
    }
    false
}

/// A connection the origin resets once it has the request is a connection
/// error and no answer of the origin's: under `fetch_retries = 1` the fetch
/// is tried again and succeeds.
#[tokio::test]
async fn a_connection_reset_before_the_answer_is_retried() {
    let (url, seen) = serve_scripted(&[Answer::Reset]);
    connector_with_retries(1)
        .fetch_image(MediaSource::Url(url), ImageFetchConfig::default())
        .await
        .expect("the retry fetches the image");
    assert_eq!(
        seen.requests.load(Ordering::SeqCst),
        2,
        "a reset, then the retry"
    );
}

/// Without retries the reset fails the fetch. The error is the one the
/// retry rule has to read as a connection error: the connection was open,
/// so the client does not report a connect error, and the origin answered
/// no status.
#[tokio::test]
async fn without_retries_a_connection_reset_fails() {
    let (url, seen) = serve_scripted(&[Answer::Reset]);
    let error = connector_with_retries(0)
        .fetch_image(MediaSource::Url(url), ImageFetchConfig::default())
        .await
        .expect_err("the reset fails the fetch");
    let http = http_error(&error);
    assert!(is_connection_reset(http), "{http:?}");
    assert!(!http.is_connect() && http.status().is_none(), "{http:?}");
    assert_eq!(
        seen.requests.load(Ordering::SeqCst),
        1,
        "no retry is configured"
    );
}

/// The reset that production sees: a kept-alive connection the client's
/// pool hands out for the next fetch, which the origin resets. The retry
/// runs on a connection of its own and succeeds.
#[tokio::test]
async fn a_reset_of_a_kept_alive_connection_is_retried_on_a_new_one() {
    let (url, seen) = serve_scripted(&[Answer::Png, Answer::Reset]);
    let connector = connector_with_retries(1);
    connector
        .fetch_image(MediaSource::Url(url.clone()), ImageFetchConfig::default())
        .await
        .expect("the first fetch");
    // The client returns the connection to its pool in a task of its own;
    // the next fetch is to find it there.
    tokio::time::sleep(Duration::from_millis(100)).await;
    connector
        .fetch_image(MediaSource::Url(url), ImageFetchConfig::default())
        .await
        .expect("the retry fetches the image");
    assert_eq!(
        seen.requests.load(Ordering::SeqCst),
        3,
        "an answer, a reset, then the retry"
    );
    assert_eq!(
        seen.connections.load(Ordering::SeqCst),
        2,
        "the reset request reused the first fetch's connection"
    );
}

/// A body the origin cuts before the length it declared is a transfer that
/// broke: under `fetch_retries = 1` the fetch is tried again and succeeds.
#[tokio::test]
async fn a_body_cut_before_its_declared_length_is_retried() {
    let (url, seen) = serve_scripted(&[Answer::CutBody]);
    connector_with_retries(1)
        .fetch_image(MediaSource::Url(url), ImageFetchConfig::default())
        .await
        .expect("the retry fetches the image");
    assert_eq!(
        seen.requests.load(Ordering::SeqCst),
        2,
        "a cut body, then the retry"
    );
}

/// Without retries the cut body fails the fetch, as the HTTP client's error
/// with no status of the origin's: half an image is never decoded.
#[tokio::test]
async fn without_retries_a_cut_body_fails() {
    let (url, seen) = serve_scripted(&[Answer::CutBody]);
    let error = connector_with_retries(0)
        .fetch_image(MediaSource::Url(url), ImageFetchConfig::default())
        .await
        .expect_err("the cut body fails the fetch");
    let http = http_error(&error);
    assert!(http.status().is_none(), "{http:?}");
    assert_eq!(
        seen.requests.load(Ordering::SeqCst),
        1,
        "no retry is configured"
    );
}

/// A retry is spent on every connection error: an origin that resets every
/// connection fails the fetch after `fetch_retries` more attempts.
#[tokio::test]
async fn a_connection_reset_is_retried_no_more_than_fetch_retries_times() {
    let (url, seen) = serve_scripted(&[Answer::Reset, Answer::Reset, Answer::Reset]);
    let error = connector_with_retries(2)
        .fetch_image(MediaSource::Url(url), ImageFetchConfig::default())
        .await
        .expect_err("every attempt is reset");
    assert!(is_connection_reset(http_error(&error)), "{error:?}");
    assert_eq!(
        seen.requests.load(Ordering::SeqCst),
        3,
        "the fetch and two retries"
    );
}

/// `max_concurrent_fetches = 2` holds five image fetches to two requests in
/// flight at the origin, and every fetch succeeds.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn at_most_max_concurrent_fetches_run_at_once() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let port = listener.local_addr().expect("local addr").port();
    let in_flight = Arc::new(AtomicUsize::new(0));
    let max_in_flight = Arc::new(AtomicUsize::new(0));
    let served = Arc::new(AtomicUsize::new(0));
    {
        let in_flight = Arc::clone(&in_flight);
        let max_in_flight = Arc::clone(&max_in_flight);
        let served = Arc::clone(&served);
        thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { break };
                let in_flight = Arc::clone(&in_flight);
                let max_in_flight = Arc::clone(&max_in_flight);
                let served = Arc::clone(&served);
                thread::spawn(move || {
                    common::read_head(&mut stream);
                    let now = in_flight.fetch_add(1, Ordering::SeqCst) + 1;
                    max_in_flight.fetch_max(now, Ordering::SeqCst);
                    // Long enough that an unlimited connector would run all
                    // five fetches at once.
                    thread::sleep(Duration::from_millis(300));
                    let _ = stream.write_all(&ok_response(&tiny_png()));
                    let _ = stream.flush();
                    served.fetch_add(1, Ordering::SeqCst);
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                });
            }
        });
    }
    let connector = connector(MediaConnectorConfig {
        fetch_timeout: Duration::from_secs(5),
        max_concurrent_fetches: Some(2),
        ..MediaConnectorConfig::default()
    });
    let mut tracker = AsyncMultiModalTracker::new(Arc::new(connector));
    for index in 0..5 {
        tracker
            .push_part(MediaContentPart::ImageUrl {
                url: format!("http://127.0.0.1:{port}/{index}.png"),
                detail: None,
                uuid: None,
                max_long_side_pixel: None,
            })
            .expect("a part");
    }
    let images = tracker
        .finalize()
        .await
        .expect("every fetch succeeds")
        .data
        .remove(&Modality::Image)
        .expect("the request carries images");
    assert_eq!(images.len(), 5);
    assert_eq!(served.load(Ordering::SeqCst), 5, "every image was fetched");
    assert!(
        max_in_flight.load(Ordering::SeqCst) <= 2,
        "in flight at the origin: {}",
        max_in_flight.load(Ordering::SeqCst)
    );
}
