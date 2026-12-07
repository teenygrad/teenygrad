/*
 * Copyright (c) 2026 teenygrad (https://teenygrad.org).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Events, plain streams and the async copies (teenygrad#391), on the GPU: a copy issued on one
// stream, an event recorded after it, and a second stream that waits for the event before
// copying the data back.
//
//   cargo test -p teeny-cuda --test test_cuda_events

use dotenv::dotenv;
use teeny_core::device::Device;
use teeny_core::device::buffer::Buffer;
use teeny_cuda::device::event::{CudaEvent, PlainStream, StreamRef, stream_wait_event};
use teeny_cuda::errors::Result;
use teeny_test::cuda as testing;

const N: usize = 1 << 20;

#[test]
fn test_second_stream_waits_for_the_first_streams_copy() -> Result<()> {
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let device = env.device;
    let src: Vec<f32> = (0..N).map(|i| i as f32 * 0.5).collect();
    let mut buf = device.buffer::<f32>(N)?;
    let (first, second) = (PlainStream::new()?, PlainStream::new()?);
    let copied = CudaEvent::new()?;

    // SAFETY: `src` outlives the copy: `to_host_on` below waits for the second stream, which
    // waits for the event recorded after the copy.
    unsafe { buf.to_device_async(&src, StreamRef::Plain(&first))? };
    copied.record(StreamRef::Plain(&first))?;
    stream_wait_event(StreamRef::Plain(&second), &copied)?;
    let mut back = vec![0.0f32; N];
    buf.to_host_on(&mut back, StreamRef::Plain(&second))?;

    assert!(
        copied.query()?,
        "the event was waited for, so it is signalled"
    );
    assert_eq!(back, src);
    first.synchronize()?;
    Ok(())
}

#[test]
fn test_host_blocks_in_event_synchronize_until_the_copy_is_done() -> Result<()> {
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let device = env.device;
    let src: Vec<f32> = (0..N).map(|i| (N - i) as f32).collect();
    let mut buf = device.buffer::<f32>(N)?;
    let done = CudaEvent::new()?;
    // SAFETY: `src` outlives the copy: the event recorded after it is synchronized below.
    unsafe { buf.to_device_async(&src, StreamRef::Default)? };
    done.record(StreamRef::Default)?;
    done.synchronize()?;
    assert!(done.query()?);
    let mut back = vec![0.0f32; N];
    buf.to_host(&mut back)?;
    assert_eq!(back, src);
    Ok(())
}

#[test]
fn test_copy_past_the_end_is_refused() -> Result<()> {
    dotenv().ok();
    let env = testing::setup_cuda_env()?;
    let mut buf = env.device.buffer::<f32>(4)?;
    // SAFETY: refused before anything is issued.
    let err = unsafe { buf.to_device_async(&[0.0; 5], StreamRef::Default) };
    assert!(err.is_err());
    let mut back = [0.0f32; 5];
    assert!(buf.to_host_on(&mut back, StreamRef::Default).is_err());
    Ok(())
}
