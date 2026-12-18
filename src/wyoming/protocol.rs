use std::io;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt};

const MAX_HEADER_LINE_BYTES: usize = 64 * 1024;
const MAX_DATA_BYTES: usize = 1024 * 1024;
const MAX_PAYLOAD_BYTES: usize = 16 * 1024 * 1024;

/// A single decoded Wyoming protocol event consisting of JSONL metadata + optional binary payload.
#[derive(Debug, Clone, PartialEq)]
pub struct WyomingEvent {
    pub event_type: String,
    pub data: Map<String, Value>,
    pub payload: Vec<u8>,
}

#[derive(Debug, Deserialize)]
struct WireHeader {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    data: Option<Map<String, Value>>,
    #[serde(default)]
    data_length: usize,
    #[serde(default)]
    payload_length: usize,
}

#[derive(Debug, Serialize)]
struct WireHeaderOut<'a> {
    #[serde(rename = "type")]
    event_type: &'a str,
    #[serde(skip_serializing_if = "Map::is_empty")]
    data: &'a Map<String, Value>,
    #[serde(skip_serializing_if = "is_zero")]
    payload_length: usize,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

impl WyomingEvent {
    pub fn new(event_type: impl Into<String>) -> Self {
        Self {
            event_type: event_type.into(),
            data: Map::new(),
            payload: Vec::new(),
        }
    }

    pub fn with_data(event_type: impl Into<String>, data: Map<String, Value>) -> Self {
        Self {
            event_type: event_type.into(),
            data,
            payload: Vec::new(),
        }
    }

    pub fn with_payload(
        event_type: impl Into<String>,
        data: Map<String, Value>,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            event_type: event_type.into(),
            data,
            payload,
        }
    }

    pub fn data_str(&self, key: &str) -> Option<&str> {
        self.data.get(key).and_then(Value::as_str)
    }

    pub fn data_u32(&self, key: &str) -> Option<u32> {
        self.data
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
    }

    pub fn data_u16(&self, key: &str) -> Option<u16> {
        self.data
            .get(key)
            .and_then(Value::as_u64)
            .and_then(|v| u16::try_from(v).ok())
    }

    /// Encodes event into canonical Wyoming wire bytes: JSONL header line + optional raw binary payload.
    pub fn encode(&self) -> io::Result<Vec<u8>> {
        let header = WireHeaderOut {
            event_type: &self.event_type,
            data: &self.data,
            payload_length: self.payload.len(),
        };
        let mut out = serde_json::to_vec(&header)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        out.push(b'\n');
        out.extend_from_slice(&self.payload);
        Ok(out)
    }
}

/// Reads one complete Wyoming event from an async buffered reader, handling fragmented TCP segments.
/// Returns `Ok(None)` on clean EOF before any header bytes.
pub async fn read_event<R>(reader: &mut R) -> io::Result<Option<WyomingEvent>>
where
    R: AsyncBufRead + Unpin,
{
    let mut line = Vec::with_capacity(256);
    loop {
        let n = read_bounded_line(reader, &mut line, MAX_HEADER_LINE_BYTES).await?;
        if n == 0 {
            return Ok(None);
        }
        // Skip accidental empty keepalive lines between events.
        if line.iter().all(|b| b.is_ascii_whitespace()) {
            line.clear();
            continue;
        }
        break;
    }

    let header: WireHeader = serde_json::from_slice(&line).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("invalid Wyoming JSONL header: {e}"),
        )
    })?;

    if header.data_length > MAX_DATA_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Wyoming data_length {} exceeds limit", header.data_length),
        ));
    }
    if header.payload_length > MAX_PAYLOAD_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Wyoming payload_length {} exceeds limit",
                header.payload_length
            ),
        ));
    }

    let mut data = header.data.unwrap_or_default();
    if header.data_length > 0 {
        // Wyoming allows extra JSON attributes in a trailing `data_length` block merged onto header `data`.
        let mut data_buf = vec![0u8; header.data_length];
        reader.read_exact(&mut data_buf).await?;
        let extra: Map<String, Value> = serde_json::from_slice(&data_buf).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid Wyoming trailing data JSON: {e}"),
            )
        })?;
        for (k, v) in extra {
            data.insert(k, v);
        }
    }

    let mut payload = Vec::new();
    if header.payload_length > 0 {
        payload.resize(header.payload_length, 0);
        reader.read_exact(&mut payload).await?;
    }

    Ok(Some(WyomingEvent {
        event_type: header.event_type,
        data,
        payload,
    }))
}

/// Writes a Wyoming event and flushes immediately so satellites receive low-latency audio frames.
pub async fn write_event<W>(writer: &mut W, event: &WyomingEvent) -> io::Result<()>
where
    W: AsyncWrite + Unpin,
{
    let wire = event.encode()?;
    writer.write_all(&wire).await?;
    writer.flush().await
}

/// Reads bytes up to `\n` with a strict upper bound so malformed clients cannot exhaust memory.
async fn read_bounded_line<R>(
    reader: &mut R,
    out: &mut Vec<u8>,
    max_len: usize,
) -> io::Result<usize>
where
    R: AsyncBufRead + Unpin,
{
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if total + take > max_len {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "Wyoming header line exceeds maximum length",
                ));
            }
            out.extend_from_slice(&available[..take]);
            reader.consume(take);
            return Ok(total + take);
        }
        let len = available.len();
        if total + len > max_len {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "Wyoming header line exceeds maximum length",
            ));
        }
        out.extend_from_slice(available);
        reader.consume(len);
        total += len;
    }
}

#[cfg(test)]
mod tests {
    use std::pin::Pin;
    use std::task::{Context, Poll};

    use serde_json::json;
    use tokio::io::{AsyncRead, BufReader, ReadBuf};

    use super::*;

    /// Adversarial reader yielding at most `max_step` bytes per poll to verify TCP fragmentation safety.
    struct ChunkedReader {
        bytes: Vec<u8>,
        pos: usize,
        max_step: usize,
    }

    impl AsyncRead for ChunkedReader {
        fn poll_read(
            mut self: Pin<&mut Self>,
            _cx: &mut Context<'_>,
            buf: &mut ReadBuf<'_>,
        ) -> Poll<io::Result<()>> {
            if self.pos >= self.bytes.len() {
                return Poll::Ready(Ok(()));
            }
            let n = (self.bytes.len() - self.pos)
                .min(self.max_step)
                .min(buf.remaining());
            buf.put_slice(&self.bytes[self.pos..self.pos + n]);
            self.pos += n;
            Poll::Ready(Ok(()))
        }
    }

    #[tokio::test]
    async fn wyoming_framing_handles_split_packets_trailing_data_and_coalesced_pcm_chunks() {
        let pcm: Vec<u8> = (0u16..320).flat_map(|s| s.to_le_bytes()).collect();

        // Event 1: uses external `data_length` block + binary `payload_length` (Python wyoming style).
        let extra_json = br#"{"rate":16000,"width":2,"channels":1}"#;
        let mut wire = Vec::new();
        wire.extend_from_slice(
            format!(
                r#"{{"type":"audio-chunk","data":{{"source":"esp32"}},"data_length":{},"payload_length":{}}}"#,
                extra_json.len(),
                pcm.len()
            )
            .as_bytes(),
        );
        wire.push(b'\n');
        wire.extend_from_slice(extra_json);
        wire.extend_from_slice(&pcm);

        // Event 2: coalesced immediately behind Event 1 with zero delimiter.
        let mut stop_data = Map::new();
        stop_data.insert("timestamp".to_string(), json!(1234));
        let stop_evt = WyomingEvent::with_data("audio-stop", stop_data);
        wire.extend_from_slice(&stop_evt.encode().expect("encode stop"));

        // Feed 7 bytes at a time to exercise header, trailing data, and binary payload boundary splits.
        let mut reader = BufReader::new(ChunkedReader {
            bytes: wire,
            pos: 0,
            max_step: 7,
        });

        let evt1 = read_event(&mut reader)
            .await
            .expect("read evt1")
            .expect("some evt1");
        assert_eq!(evt1.event_type, "audio-chunk");
        assert_eq!(evt1.data_str("source"), Some("esp32"));
        assert_eq!(evt1.data_u32("rate"), Some(16000));
        assert_eq!(evt1.data_u16("width"), Some(2));
        assert_eq!(evt1.data_u16("channels"), Some(1));
        assert_eq!(evt1.payload, pcm);

        let evt2 = read_event(&mut reader)
            .await
            .expect("read evt2")
            .expect("some evt2");
        assert_eq!(evt2.event_type, "audio-stop");
        assert_eq!(evt2.data_u32("timestamp"), Some(1234));
        assert!(evt2.payload.is_empty());

        assert!(read_event(&mut reader).await.expect("eof").is_none());
    }
}
