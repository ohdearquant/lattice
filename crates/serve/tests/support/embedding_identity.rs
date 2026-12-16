use axum::{
    Router,
    body::{Body, Bytes, to_bytes},
    http::{Request, StatusCode},
};
use lattice_arch::embedding_space::{IdentityMode, KnownEmbeddingSpaceId};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};
use tower::ServiceExt as _;

pub(super) async fn request(app: &Router, body: &Value, headers: &[&str]) -> (StatusCode, Bytes) {
    let mut req = Request::post("/v1/embeddings").header("content-type", "application/json");
    for value in headers {
        req = req.header("Lattice-Embedding-Identity", *value);
    }
    let response = app
        .clone()
        .oneshot(req.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    (
        response.status(),
        to_bytes(response.into_body(), 1 << 20).await.unwrap(),
    )
}

pub(super) async fn check_busy(app: &Router) {
    let input = json!({"input": "a"});
    let empty = json!({"input": []});
    let cases: &[(&Value, &[&str], &str)] = &[
        (&empty, &["v2"], "invalid_input"),
        (&input, &["v2"], "invalid_request"),
        (&input, &[""], "invalid_request"),
        (&input, &["V1"], "invalid_request"),
        (&input, &["v1,v1"], "invalid_request"),
        (&input, &["v1", "v1"], "invalid_request"),
        (&input, &["v1"], "server_busy"),
    ];
    for &(body, headers, code) in cases {
        let (status, bytes) = request(app, body, headers).await;
        let expected = if code == "server_busy" {
            StatusCode::SERVICE_UNAVAILABLE
        } else {
            StatusCode::BAD_REQUEST
        };
        assert_eq!(status, expected, "{body} {headers:?}");
        let error: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(error["error"]["code"], code, "{body} {headers:?}");
        assert!(error.get("data").is_none());
    }
}

fn vectors(bytes: &[u8]) -> Vec<String> {
    #[derive(Deserialize)]
    struct List {
        data: Vec<Row>,
    }
    #[derive(Deserialize)]
    struct Row {
        embedding: Box<RawValue>,
    }
    let list: List = serde_json::from_slice(bytes).unwrap();
    list.data
        .into_iter()
        .map(|row| row.embedding.get().to_owned())
        .collect()
}

pub(super) async fn compare(
    ordinary: &Router,
    identified: &Router,
    body: Value,
    rows: usize,
) -> Vec<KnownEmbeddingSpaceId> {
    let (status, plain) = request(ordinary, &body, &[]).await;
    assert_eq!(status, StatusCode::OK);
    let (status, silent) = request(identified, &body, &[]).await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(silent, plain);
    let expected: Value = serde_json::from_slice(&plain).unwrap();
    let mut ids = Vec::new();
    for (app, known) in [(ordinary, false), (identified, true)] {
        let (status, bytes) = request(app, &body, &["v1"]).await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(vectors(&bytes), vectors(&plain));
        let mut actual: Value = serde_json::from_slice(&bytes).unwrap();
        let data = actual["data"].as_array_mut().unwrap();
        assert_eq!(data.len(), rows);
        for (index, row) in data.iter_mut().enumerate() {
            let item = row.as_object_mut().unwrap();
            assert_eq!(item["index"], index);
            let backend = item.remove("backend").unwrap();
            assert_eq!(backend, "cpu");
            let space = item.remove("space").unwrap();
            if known {
                let id: KnownEmbeddingSpaceId = space["id"].as_str().unwrap().parse().unwrap();
                assert_eq!(id.mode(), IdentityMode::Full);
                assert_eq!(space, json!({"status": "known", "id": id.to_string()}));
                ids.push(id);
            } else {
                assert_eq!(space, json!({"status": "unavailable"}));
            }
        }
        assert_eq!(actual, expected);
    }
    ids
}
