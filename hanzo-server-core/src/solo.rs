//! One engine on a computer: the one hanzod runs.
//!
//! hanzod keeps a model loaded and shares it with everything on the computer. A second engine
//! would take the GPU and the memory from it, so none loads a model there unless hanzod started
//! it. Weights may still be converted, which serves nobody. A computer without hanzod is not
//! affected.

use anyhow::Result;
use std::time::Duration;

/// Where hanzod answers.
const HANZOD: &str = "http://127.0.0.1:3690";

/// Refuses to go on when hanzod runs here and did not start this process.
pub(crate) async fn check() -> Result<()> {
    if hanzo_engine::memory_admission::is_hanzods() || !answers(HANZOD).await {
        return Ok(());
    }
    anyhow::bail!(
        "hanzod runs the engine on this computer, and a second one would compete with it. Ask \
         the loaded model at {HANZOD}/v1, or change it with POST {HANZOD}/v1/ai/swap."
    )
}

/// Whether hanzod is what answers at `url`.
async fn answers(url: &str) -> bool {
    let ask = async {
        reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(2))
            .build()?
            .get(format!("{url}/health"))
            .send()
            .await?
            .json::<serde_json::Value>()
            .await
    };
    ask.await.is_ok_and(|said| said["service"] == "hanzod")
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    /// A server that gives every caller `body`.
    async fn serves(body: &'static str) -> String {
        let port = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", port.local_addr().unwrap());
        tokio::spawn(async move {
            while let Ok((mut caller, _)) = port.accept().await {
                let _ = caller.read(&mut [0; 1024]).await;
                let said = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = caller.write_all(said.as_bytes()).await;
            }
        });
        url
    }

    #[tokio::test]
    async fn only_hanzod_counts() {
        for (body, hanzod) in [
            (r#"{"ok":true,"service":"hanzod"}"#, true),
            (r#"{"ok":true,"service":"other"}"#, false),
            ("not json", false),
        ] {
            let url = serves(body).await;
            assert_eq!(answers(&url).await, hanzod, "{body}");
        }
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let gone = port.local_addr().unwrap();
        drop(port);
        assert!(!answers(&format!("http://{gone}")).await);
    }
}
