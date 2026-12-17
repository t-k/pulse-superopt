use std::arch::aarch64::*;
use std::hint::black_box;
use std::time::Instant;

/// F* LRAT-proved 16B NEON memchr2 kernel (`multi_cmp_or__first_pos`, verified by PulseEquiv v0.8.0).
#[inline(always)]
unsafe fn popt_memchr2_16(p: *const u8, a: u8, b: u8) -> usize {
    let v = vld1q_u8(p);
    let m = vorrq_u8(vceqq_u8(v, vdupq_n_u8(a)), vceqq_u8(v, vdupq_n_u8(b)));
    let shr = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
    let bits = vget_lane_u64(vreinterpret_u64_u8(shr), 0);
    if bits == 0 {
        16
    } else {
        (bits.trailing_zeros() >> 2) as usize
    }
}

/// F* LRAT-proved 16B NEON memchr3 kernel (`multi_cmp_or__first_pos`, verified by PulseEquiv v0.8.0).
#[inline(always)]
unsafe fn popt_memchr3_16(p: *const u8, a: u8, b: u8, c: u8) -> usize {
    let v = vld1q_u8(p);
    let m = vorrq_u8(
        vorrq_u8(vceqq_u8(v, vdupq_n_u8(a)), vceqq_u8(v, vdupq_n_u8(b))),
        vceqq_u8(v, vdupq_n_u8(c)),
    );
    let shr = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
    let bits = vget_lane_u64(vreinterpret_u64_u8(shr), 0);
    if bits == 0 {
        16
    } else {
        (bits.trailing_zeros() >> 2) as usize
    }
}

#[inline(never)]
fn popt_memchr2(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let mut i = 0;
    // F* LRAT-proved 64B (4x16B) unrolled NEON loop with deferred vmaxvq_u8 for long buffers
    if len >= 64 {
        unsafe {
            let va = vdupq_n_u8(a);
            let vb = vdupq_n_u8(b);
            while i + 64 <= len {
                let p0 = ptr.add(i);
                let v0 = vld1q_u8(p0);
                let v1 = vld1q_u8(p0.add(16));
                let v2 = vld1q_u8(p0.add(32));
                let v3 = vld1q_u8(p0.add(48));
                let m0 = vorrq_u8(vceqq_u8(v0, va), vceqq_u8(v0, vb));
                let m1 = vorrq_u8(vceqq_u8(v1, va), vceqq_u8(v1, vb));
                let m2 = vorrq_u8(vceqq_u8(v2, va), vceqq_u8(v2, vb));
                let m3 = vorrq_u8(vceqq_u8(v3, va), vceqq_u8(v3, vb));
                let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
                if vmaxvq_u8(any) != 0 {
                    for (off, m) in [(0usize, m0), (16, m1), (32, m2), (48, m3)] {
                        let shr = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
                        let bits = vget_lane_u64(vreinterpret_u64_u8(shr), 0);
                        if bits != 0 {
                            return Some(i + off + (bits.trailing_zeros() >> 2) as usize);
                        }
                    }
                }
                i += 64;
            }
        }
    }
    while i + 16 <= len {
        let hit = unsafe { popt_memchr2_16(ptr.add(i), a, b) };
        if hit < 16 {
            return Some(i + hit);
        }
        i += 16;
    }
    while i < len {
        let ch = haystack[i];
        if ch == a || ch == b {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(never)]
fn popt_memchr3(haystack: &[u8], a: u8, b: u8, c: u8) -> Option<usize> {
    let len = haystack.len();
    let ptr = haystack.as_ptr();
    let mut i = 0;
    if len >= 64 {
        unsafe {
            let va = vdupq_n_u8(a);
            let vb = vdupq_n_u8(b);
            let vc = vdupq_n_u8(c);
            while i + 64 <= len {
                let p0 = ptr.add(i);
                let v0 = vld1q_u8(p0);
                let v1 = vld1q_u8(p0.add(16));
                let v2 = vld1q_u8(p0.add(32));
                let v3 = vld1q_u8(p0.add(48));
                let m0 = vorrq_u8(vorrq_u8(vceqq_u8(v0, va), vceqq_u8(v0, vb)), vceqq_u8(v0, vc));
                let m1 = vorrq_u8(vorrq_u8(vceqq_u8(v1, va), vceqq_u8(v1, vb)), vceqq_u8(v1, vc));
                let m2 = vorrq_u8(vorrq_u8(vceqq_u8(v2, va), vceqq_u8(v2, vb)), vceqq_u8(v2, vc));
                let m3 = vorrq_u8(vorrq_u8(vceqq_u8(v3, va), vceqq_u8(v3, vb)), vceqq_u8(v3, vc));
                let any = vorrq_u8(vorrq_u8(m0, m1), vorrq_u8(m2, m3));
                if vmaxvq_u8(any) != 0 {
                    for (off, m) in [(0usize, m0), (16, m1), (32, m2), (48, m3)] {
                        let shr = vshrn_n_u16(vreinterpretq_u16_u8(m), 4);
                        let bits = vget_lane_u64(vreinterpret_u64_u8(shr), 0);
                        if bits != 0 {
                            return Some(i + off + (bits.trailing_zeros() >> 2) as usize);
                        }
                    }
                }
                i += 64;
            }
        }
    }
    while i + 16 <= len {
        let hit = unsafe { popt_memchr3_16(ptr.add(i), a, b, c) };
        if hit < 16 {
            return Some(i + hit);
        }
        i += 16;
    }
    while i < len {
        let ch = haystack[i];
        if ch == a || ch == b || ch == c {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline(never)]
fn crate_memchr2(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
    memchr::memchr2(a, b, haystack)
}

#[inline(never)]
fn crate_memchr3(haystack: &[u8], a: u8, b: u8, c: u8) -> Option<usize> {
    memchr::memchr3(a, b, c, haystack)
}

fn bootstrap_ci(ratios: &[f64]) -> (f64, f64, f64) {
    let mut sorted = ratios.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med = sorted[sorted.len() / 2];
    let mut rng: u64 = 0x9e3779b97f4a7c15;
    let mut boots = Vec::with_capacity(2000);
    let mut sample = vec![0.0; ratios.len()];
    for _ in 0..2000 {
        for s in sample.iter_mut() {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let idx = ((rng >> 33) as usize) % ratios.len();
            *s = ratios[idx];
        }
        sample.sort_by(|a, b| a.partial_cmp(b).unwrap());
        boots.push(sample[sample.len() / 2]);
    }
    boots.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (med, boots[50], boots[1950])
}

fn bench_pair<F1, F2>(name: &str, buf: &[u8], iters: usize, blocks: usize, f_base: F1, f_popt: F2)
where
    F1: Fn(&[u8]) -> Option<usize>,
    F2: Fn(&[u8]) -> Option<usize>,
{
    assert_eq!(f_base(buf), f_popt(buf), "mismatch on {}", name);
    // Warmup
    let mut sink = 0usize;
    for _ in 0..(iters / 5) {
        sink = sink.wrapping_add(f_base(black_box(buf)).unwrap_or(0));
        sink = sink.wrapping_add(f_popt(black_box(buf)).unwrap_or(0));
    }
    let mut ratios = Vec::with_capacity(blocks);
    for b in 0..blocks {
        let (base_ns, popt_ns) = if b % 2 == 0 {
            let t0 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_base(black_box(buf)).unwrap_or(0)); }
            let a1 = t0.elapsed().as_nanos() as f64;
            let t1 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_popt(black_box(buf)).unwrap_or(0)); }
            let b1 = t1.elapsed().as_nanos() as f64;
            let t2 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_popt(black_box(buf)).unwrap_or(0)); }
            let b2 = t2.elapsed().as_nanos() as f64;
            let t3 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_base(black_box(buf)).unwrap_or(0)); }
            let a2 = t3.elapsed().as_nanos() as f64;
            (a1 + a2, b1 + b2)
        } else {
            let t0 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_popt(black_box(buf)).unwrap_or(0)); }
            let b1 = t0.elapsed().as_nanos() as f64;
            let t1 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_base(black_box(buf)).unwrap_or(0)); }
            let a1 = t1.elapsed().as_nanos() as f64;
            let t2 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_base(black_box(buf)).unwrap_or(0)); }
            let a2 = t2.elapsed().as_nanos() as f64;
            let t3 = Instant::now();
            for _ in 0..iters { sink = sink.wrapping_add(f_popt(black_box(buf)).unwrap_or(0)); }
            let b2 = t3.elapsed().as_nanos() as f64;
            (a1 + a2, b1 + b2)
        };
        ratios.push(base_ns / popt_ns);
    }
    black_box(sink);
    let (med, lo, hi) = bootstrap_ci(&ratios);
    let verdict = if lo > 1.01 { "WIN" } else if hi < 0.99 { "LOSS" } else { "TIE" };
    println!(
        "{:<26} vs memchr 2.7.4: {:.2}x ({:+.1}%, 95%CI [{:.2}x, {:.2}x]) {}",
        name,
        med,
        (med - 1.0) * 100.0,
        lo,
        hi,
        verdict
    );
}

fn main() {
    for &sz in &[32usize, 64, 512, 4096] {
        let mut buf = vec![b'a'; sz];
        buf[sz - 1] = b'\n';
        let iters = match sz {
            32 => 200_000,
            64 => 150_000,
            512 => 40_000,
            _ => 8_000,
        };
        bench_pair(
            &format!("memchr2 ({}B)", sz),
            &buf,
            iters,
            25,
            |s| crate_memchr2(s, b'\r', b'\n'),
            |s| popt_memchr2(s, b'\r', b'\n'),
        );
        bench_pair(
            &format!("memchr3 ({}B)", sz),
            &buf,
            iters,
            25,
            |s| crate_memchr3(s, b'"', b'\\', b'\n'),
            |s| popt_memchr3(s, b'"', b'\\', b'\n'),
        );
    }
}
