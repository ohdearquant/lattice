//! Log events that compile to nothing without the `tracing` feature.

macro_rules! events {
    ($d:tt $($level:ident)*) => {$(
        /// The `tracing` macro of the same name, or nothing without the `tracing` feature.
        #[doc(hidden)]
        #[cfg(feature = "tracing")]
        #[macro_export]
        macro_rules! $level {
            ($d($d event:tt)*) => { $crate::tracing::$level!($d($d event)*) };
        }

        /// The `tracing` macro of the same name, or nothing without the `tracing` feature.
        #[doc(hidden)]
        #[cfg(not(feature = "tracing"))]
        #[macro_export]
        macro_rules! $level {
            ($d($d event:tt)*) => {
                if false {
                    $crate::unlogged!($d($d event)*);
                }
            };
        }
    )*};
}

events!($ debug info warn);

/// Type-checks the parts of an event and counts them as used.
#[doc(hidden)]
#[cfg(any(test, not(feature = "tracing")))]
#[macro_export]
macro_rules! unlogged {
    () => {};
    ($(%)? $format:literal $($args:tt)*) => { let _ = ::core::format_args!($format $($args)*); };
    ($name:ident = %$value:expr $(, $($rest:tt)*)?) => { $crate::unlogged!(%$value $(, $($rest)*)?) };
    ($name:ident = ?$value:expr $(, $($rest:tt)*)?) => { $crate::unlogged!(?$value $(, $($rest)*)?) };
    ($name:ident = $value:expr $(, $($rest:tt)*)?) => { $crate::unlogged!(?$value $(, $($rest)*)?) };
    (%$value:expr $(, $($rest:tt)*)?) => {
        let _ = ::core::format_args!("{}", $value);
        $crate::unlogged!($($($rest)*)?);
    };
    (?$value:expr $(, $($rest:tt)*)?) => {
        let _ = ::core::format_args!("{:?}", $value);
        $crate::unlogged!($($($rest)*)?);
    };
}

#[cfg(test)]
#[test]
fn an_event_that_is_not_logged_evaluates_nothing() {
    let count = std::cell::Cell::new(0);
    let next = || count.replace(count.get() + 1);
    if false {
        unlogged!(a = %next(), b = ?next(), c = next(), %count.get(), ?count, "text {} {count:?}", next());
    }
    assert_eq!(count.get(), 0);
    unlogged!(a = next(), "text {}", next());
    assert_eq!(count.get(), 2);
}

#[cfg(all(test, feature = "tracing"))]
#[test]
fn an_event_that_is_logged_keeps_its_level_module_and_fields() {
    use crate::tracing::{Event, Metadata, Subscriber, span, subscriber};
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Seen(Arc<Mutex<Vec<String>>>);
    impl Subscriber for Seen {
        fn enabled(&self, _: &Metadata<'_>) -> bool {
            true
        }
        fn new_span(&self, _: &span::Attributes<'_>) -> span::Id {
            span::Id::from_u64(1)
        }
        fn record(&self, _: &span::Id, _: &span::Record<'_>) {}
        fn record_follows_from(&self, _: &span::Id, _: &span::Id) {}
        fn event(&self, event: &Event<'_>) {
            let about = event.metadata();
            let mut line = format!("{} {}", about.level(), about.target());
            event.record(&mut |field: &crate::tracing::field::Field,
                               value: &dyn std::fmt::Debug| {
                line += &format!(" {field}={value:?}");
            });
            self.0.lock().unwrap().push(line);
        }
        fn enter(&self, _: &span::Id) {}
        fn exit(&self, _: &span::Id) {}
    }

    let seen = Seen::default();
    subscriber::with_default(seen.clone(), || {
        warn!(size = 3, path = %"a b", "text {}", 7);
    });
    assert_eq!(
        *seen.0.lock().unwrap(),
        [format!(
            "WARN {} message=text 7 size=3 path=a b",
            module_path!()
        )]
    );
}
