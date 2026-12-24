//! The planner and the report viewer behind the website.
//!
//! The page does all fetching and file reading and passes the results in. The
//! interface is four plain exports, so no binding generator is needed: `alloc` a
//! buffer, write the request into it, call `plan` or `report`, read the JSON
//! reply, `dealloc` it. See `site/calibrate.js`.

#[cfg(feature = "planner")]
mod planner;
#[cfg(feature = "viewer")]
mod viewer;

use anyhow::Result;
use serde::Serialize;

#[derive(Serialize)]
#[serde(rename_all = "snake_case")]
enum Reply<T> {
    Report(T),
    Error(String),
}

fn reply<T: Serialize>(result: Result<T>) -> Vec<u8> {
    let reply = match result {
        Ok(r) => Reply::Report(r),
        Err(e) => Reply::Error(format!("{e:#}")),
    };
    serde_json::to_vec(&reply).expect("a report is always valid JSON")
}

/// Hand a reply to the page: its address in the upper 32 bits, its length in
/// the lower 32.
fn hand_over(reply: Vec<u8>) -> u64 {
    let out = reply.into_boxed_slice();
    let n = out.len() as u64;
    let address = Box::into_raw(out).cast::<u8>() as usize as u64;
    (address << 32) | n
}

/// A buffer of `len` bytes for the request.
#[no_mangle]
pub extern "C" fn alloc(len: usize) -> *mut u8 {
    Box::into_raw(vec![0u8; len].into_boxed_slice()).cast()
}

/// Free a buffer from `alloc`, `plan` or `report`.
///
/// # Safety
/// `ptr` and `len` must describe a buffer from this module that is not yet freed.
#[no_mangle]
pub unsafe extern "C" fn dealloc(ptr: *mut u8, len: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
}
