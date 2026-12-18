//! Clocks that also work in the browser, where `std::time::Instant::now`
//! and `SystemTime::now` panic.
pub use std::time::Duration;
pub use web_time::{Instant, SystemTime, UNIX_EPOCH};
