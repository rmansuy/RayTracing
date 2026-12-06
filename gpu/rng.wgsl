// The random number generator of the renderer (PCG32, see core/sampling.h). The shading
// language has no 64-bit integers: the state is kept as two 32-bit halves.

struct U64 { hi: u32, lo: u32 }

// Full 64-bit product of two 32-bit numbers.
fn mul32(a: u32, b: u32) -> U64 {
    let a0 = a & 0xffffu; let a1 = a >> 16u;
    let b0 = b & 0xffffu; let b1 = b >> 16u;
    let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
    let mid = (p00 >> 16u) + (p01 & 0xffffu) + (p10 & 0xffffu);
    return U64(p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u), (p00 & 0xffffu) | (mid << 16u));
}

fn add64(a: U64, b: U64) -> U64 {
    let lo = a.lo + b.lo;
    return U64(a.hi + b.hi + u32(lo < a.lo), lo);
}

// Low 64 bits of a * 6364136223846793005.
fn times_multiplier(a: U64) -> U64 {
    let mh = 0x5851f42du; let ml = 0x4c957f2du;
    let low = mul32(a.lo, ml);
    return U64(low.hi + a.hi * ml + a.lo * mh, low.lo);
}

struct Rng { state: U64, step: U64 }

fn rng_next(rng: ptr<function, Rng>) -> u32 {
    let old = (*rng).state;
    (*rng).state = add64(times_multiplier(old), (*rng).step);
    // ((old >> 18) ^ old) >> 27, kept on 32 bits, then turned by the top 5 bits of old.
    let x = U64(old.hi ^ (old.hi >> 18u), old.lo ^ ((old.lo >> 18u) | (old.hi << 14u)));
    let mixed = (x.lo >> 27u) | (x.hi << 5u);
    let turn = old.hi >> 27u;
    return (mixed >> turn) | (mixed << ((32u - turn) & 31u));
}

fn rng_start(seed: u32, stream: u32) -> Rng {
    var rng = Rng(U64(0u, 0u), U64(stream >> 31u, (stream << 1u) | 1u));
    rng_next(&rng);
    rng.state = add64(rng.state, U64(0u, seed));
    rng_next(&rng);
    return rng;
}

// A random number in [0, 1) that single precision holds exactly.
fn random_float(rng: ptr<function, Rng>) -> f32 {
    return f32(rng_next(rng) >> 8u) * (1.0 / 16777216.0);
}
