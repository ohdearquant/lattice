//! Keep the first failed submission until the owning session is reset.
use super::signpost::{Label, Scope, interval_in};
use lattice_inference_core::InferenceError;
use metal::{CommandBufferRef, MTLCommandBufferStatus};
use std::sync::OnceLock;

pub(crate) type Result<T> = std::result::Result<T, InferenceError>;

#[derive(Default)]
pub(crate) struct Commands(OnceLock<(&'static str, MTLCommandBufferStatus)>);

impl Commands {
    pub(crate) fn submit(&self, cmd: &CommandBufferRef, site: &'static str) -> Result<()> {
        self.submit_in(cmd, site, Scope::NotDecode)
    }

    pub(crate) fn submit_in(
        &self,
        cmd: &CommandBufferRef,
        site: &'static str,
        scope: Scope,
    ) -> Result<()> {
        {
            let _commit = interval_in(scope, Label::DecodeCbCommit);
            cmd.commit();
        }
        {
            let _wait = interval_in(scope, Label::DecodeCbWait);
            cmd.wait_until_completed();
        }
        let status = cmd.status();
        #[cfg(test)]
        let status = fault::observe(site, status);
        if status != MTLCommandBufferStatus::Completed {
            let _ = self.0.set((site, status));
        }
        self.check()
    }

    pub(crate) fn check(&self) -> Result<()> {
        if let Some((site, status)) = self.0.get() {
            return Err(InferenceError::Inference(format!(
                "Metal command {site} ended with {status:?}"
            )));
        }
        Ok(())
    }

    pub(crate) fn failed(&self) -> bool {
        self.0.get().is_some()
    }

    pub(crate) fn reset(&mut self) {
        let _ = self.0.take();
    }
}

#[cfg(test)]
pub(crate) mod fault {
    use super::MTLCommandBufferStatus;
    use std::cell::Cell;

    #[derive(Clone, Copy)]
    struct Target {
        site: &'static str,
        remaining: usize,
        after: usize,
    }
    thread_local! {
        static ACTIVE: Cell<Option<Target>> = const { Cell::new(None) };
    }

    pub(crate) struct Injection;

    impl Drop for Injection {
        fn drop(&mut self) {
            ACTIVE.set(None);
        }
    }

    impl Injection {
        pub(crate) fn at(site: &'static str, nth: usize) -> Self {
            assert!(nth > 0 && ACTIVE.get().is_none());
            ACTIVE.set(Some(Target {
                site,
                remaining: nth,
                after: 0,
            }));
            Self
        }

        pub(crate) fn fired() -> bool {
            ACTIVE.get().is_some_and(|t| t.remaining == 0)
        }

        pub(crate) fn decode_profile(default: bool) -> bool {
            ACTIVE.get().map_or(default, |t| t.site == "decode.profile")
        }

        pub(crate) fn check(self, later: usize) {
            let target = ACTIVE.get().unwrap();
            assert_eq!(target.remaining, 0, "{} was not exercised", target.site);
            assert_eq!(target.after, later, "commands after {}", target.site);
        }
    }

    pub(super) fn observe(
        site: &'static str,
        status: MTLCommandBufferStatus,
    ) -> MTLCommandBufferStatus {
        let Some(mut target) = ACTIVE.get() else {
            return status;
        };
        assert_eq!(
            status,
            MTLCommandBufferStatus::Completed,
            "actual failure at {site}"
        );
        if target.remaining == 0 {
            target.after += 1;
        } else if target.site == site {
            target.remaining -= 1;
            if target.remaining == 0 {
                ACTIVE.set(Some(target));
                return MTLCommandBufferStatus::Error;
            }
        }
        ACTIVE.set(Some(target));
        status
    }
}
