//! Test helpers for the downloaders ([`crate::hub`], [`crate::update`]): temp folders and a
//! small HTTP/1.1 file server.

use std::{
    fs,
    io::{self, BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use sha2::{Digest, Sha256};

/// A temp folder removed on drop.
pub struct Temp(pub PathBuf);

impl Temp {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("sabitori-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Temp {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Serves `root` over HTTP/1.1 on 127.0.0.1: `GET /redirect/<p>` answers 302 to `/<p>` (as HF
/// resolve URLs and GitHub release downloads redirect to a CDN), `GET /<p>` the file, honouring
/// `Range: bytes=N-` with 206. Records every request's path and Range header.
pub struct Server {
    /// `http://127.0.0.1:<port>/redirect`.
    pub base: String,
    requests: Arc<Log>,
}

/// Request path and Range header per request.
type Log = Mutex<Vec<(String, Option<String>)>>;

impl Server {
    pub fn start(root: PathBuf) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}/redirect", listener.local_addr().unwrap());
        let requests = Arc::new(Mutex::new(Vec::new()));
        let log = requests.clone();
        std::thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let (root, log) = (root.clone(), log.clone());
                std::thread::spawn(move || {
                    let _ = serve(stream, &root, &log);
                });
            }
        });
        Self { base, requests }
    }

    /// Paths and Range headers of the requests the redirects led to.
    pub fn ranges(&self) -> Vec<(String, Option<String>)> {
        self.requests.lock().unwrap().iter().filter(|(p, _)| !p.starts_with("/redirect")).cloned().collect()
    }
}

fn serve(stream: TcpStream, root: &Path, log: &Log) -> io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut out = stream;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line)? == 0 {
            return Ok(());
        }
        let path = line.split_whitespace().nth(1).unwrap_or("/").to_owned();
        let mut range = None;
        loop {
            let mut h = String::new();
            reader.read_line(&mut h)?;
            let h = h.trim_end();
            if h.is_empty() {
                break;
            }
            if let Some((k, v)) = h.split_once(':')
                && k.eq_ignore_ascii_case("range")
            {
                range = Some(v.trim().to_owned());
            }
        }
        log.lock().unwrap().push((path.clone(), range.clone()));
        if let Some(rest) = path.strip_prefix("/redirect") {
            write!(out, "HTTP/1.1 302 Found\r\nLocation: {rest}\r\nContent-Length: 0\r\n\r\n")?;
            continue;
        }
        let file = root.join(decode(path.trim_start_matches('/')));
        let Ok(data) = fs::read(&file) else {
            write!(out, "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")?;
            continue;
        };
        let start = range.as_deref().and_then(|r| r.strip_prefix("bytes=")?.strip_suffix('-')?.parse::<usize>().ok());
        match start {
            Some(s) if s < data.len() => {
                write!(
                    out,
                    "HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes {s}-{}/{}\r\n\r\n",
                    data.len() - s,
                    data.len() - 1,
                    data.len()
                )?;
                out.write_all(&data[s..])?;
            }
            _ => {
                write!(out, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", data.len())?;
                out.write_all(&data)?;
            }
        }
        out.flush()?;
    }
}

fn decode(path: &str) -> String {
    let (b, mut out, mut i) = (path.as_bytes(), Vec::new(), 0);
    while i < b.len() {
        if b[i] == b'%' {
            out.push(u8::from_str_radix(&path[i + 1..i + 3], 16).unwrap());
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8(out).unwrap()
}

/// Lowercase hex sha256 of `data`.
pub fn sha(data: &[u8]) -> String {
    Sha256::digest(data).iter().map(|b| format!("{b:02x}")).collect()
}
