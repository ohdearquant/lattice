//! An external implementation can keep its macro, its borrowed state and dynamic dispatch.

use async_trait::async_trait;
use lattice_embed::{EmbeddingModel, EmbeddingService, Result};
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

struct External<'a>(&'a AtomicUsize);

#[async_trait]
impl EmbeddingService for External<'_> {
    async fn embed(&self, texts: &[String], _: EmbeddingModel) -> Result<Vec<Vec<f32>>> {
        self.0.fetch_add(1, Relaxed);
        tokio::task::yield_now().await;
        Ok(texts.iter().map(|s| vec![s.len() as f32]).collect())
    }

    fn supports_model(&self, _: EmbeddingModel) -> bool {
        true
    }

    fn name(&self) -> &'static str {
        "external"
    }
}

type Batch = Result<Vec<Vec<f32>>>;

fn request<'s: 'f, 't: 'f, 'f>(
    service: &'s dyn EmbeddingService,
    texts: &'t [String],
) -> Pin<Box<dyn Future<Output = Batch> + Send + 'f>> {
    service.embed(texts, EmbeddingModel::BgeSmallEnV15)
}

#[tokio::test]
async fn external_service_supports_lazy_borrowed_calls() {
    let calls = AtomicUsize::new(0);
    let service: &dyn EmbeddingService = &External(&calls);
    let texts = [String::from("one"), String::from("four")];
    drop(request(service, &texts));
    let future = request(service, &texts);
    assert_eq!(calls.load(Relaxed), 0);
    assert_eq!(future.await.unwrap(), [vec![3.0], vec![4.0]]);
    let single = service.embed_one("hi", EmbeddingModel::BgeSmallEnV15);
    assert_eq!(calls.load(Relaxed), 1);
    assert_eq!(single.await.unwrap(), [2.0]);
    assert_eq!(calls.load(Relaxed), 2);
}
