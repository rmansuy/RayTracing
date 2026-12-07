// The formulas of the scene run one instruction at a time, from the table of
// instructions: follows gpu::run_program (src/gpu/tables.cpp) step by step. Slow on a
// graphics processor; kept to check the translated formulas against it.

const MAX_STACK = 64;
const MAX_SLOTS = 256;

// How many values each builtin takes, in the order of expr::BuiltinId.
fn builtin_args(id: u32) -> i32 {
    switch id {
        case 3u, 12u, 13u, 14u, 15u, 21u, 25u, 29u { return 2; }
        case 16u, 22u, 23u, 24u, 27u, 28u { return 3; }
        default { return 1; }
    }
}

fn call_builtin(id: u32, a: f32, b: f32, c: f32) -> f32 {
    switch id {
        case 0u { return abs(a); }
        case 1u { return sqrt(a); }
        case 2u { return a * a; }
        case 3u { return power(a, b); }
        case 4u { return exp(a); }
        case 5u { return log(a); }
        case 6u { return sin(a); }
        case 7u { return cos(a); }
        case 8u { return tan(a); }
        case 9u { return asin(a); }
        case 10u { return acos(a); }
        case 11u { return atan(a); }
        case 12u { return atan2(a, b); }
        case 13u { return sqrt(a * a + b * b); }
        case 14u { return min(a, b); }
        case 15u { return max(a, b); }
        case 16u { return min(max(a, b), c); }
        case 17u { return floor(a); }
        case 18u { return ceil(a); }
        case 19u { return round_away(a); }
        case 20u { return sign(a); }
        case 21u { return signed_power(a, b); }
        case 22u { return smooth_step(a, b, c); }
        case 23u { return a + (b - a) * c; }
        case 24u { return select(c, b, a != 0.0); }
        case 25u { return a - b * floor(a / b); }
        case 26u { return a * 0.017453292519943295; }
        case 27u { return noise3(a, b, c); }
        case 28u { return fbm3(a, b, c); }
        case 29u { return random_of(a, b); }
        default { return 0.0; }
    }
}

// What a formula works on: its table of values (the first ones hold its parameters) and
// its stack.
struct Scratch { slots: array<f32, MAX_SLOTS>, st: array<f32, MAX_STACK> }

// Runs a formula on its table of values.
fn run_program(program: u32, scratch: ptr<function, Scratch>) {
    let p = programs[program];
    var sp = 0;
    for (var pc = p.first; pc < p.first + p.count; pc++) {
        let in = code[pc];
        switch in.op {
            case 0u { (*scratch).st[sp] = bitcast<f32>(in.arg); sp++; }
            case 1u { (*scratch).st[sp] = (*scratch).slots[in.arg]; sp++; }
            case 2u { sp--; (*scratch).slots[in.arg] = (*scratch).st[sp]; }
            case 3u { sp--; (*scratch).st[sp - 1] += (*scratch).st[sp]; }
            case 4u { sp--; (*scratch).st[sp - 1] -= (*scratch).st[sp]; }
            case 5u { sp--; (*scratch).st[sp - 1] *= (*scratch).st[sp]; }
            case 6u { sp--; (*scratch).st[sp - 1] /= (*scratch).st[sp]; }
            case 7u { sp--; (*scratch).st[sp - 1] = power((*scratch).st[sp - 1], (*scratch).st[sp]); }
            case 8u { (*scratch).st[sp - 1] = -(*scratch).st[sp - 1]; }
            case 9u { (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] == 0.0); }
            case 10u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] < (*scratch).st[sp]); }
            case 11u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] > (*scratch).st[sp]); }
            case 12u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] <= (*scratch).st[sp]); }
            case 13u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] >= (*scratch).st[sp]); }
            case 14u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] == (*scratch).st[sp]); }
            case 15u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] != (*scratch).st[sp]); }
            case 16u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] != 0.0 && (*scratch).st[sp] != 0.0); }
            case 17u { sp--; (*scratch).st[sp - 1] = truth((*scratch).st[sp - 1] != 0.0 || (*scratch).st[sp] != 0.0); }
            case 18u {
                let args = builtin_args(in.arg);
                sp -= args;
                // Values past the ones the builtin takes are read but not used.
                (*scratch).st[sp] = call_builtin(in.arg, (*scratch).st[sp], (*scratch).st[min(sp + 1, MAX_STACK - 1)], (*scratch).st[min(sp + 2, MAX_STACK - 1)]);
                sp++;
            }
            case 19u { (*scratch).st[sp - 1] = spline(in.arg, (*scratch).st[sp - 1]); }
            case 20u {
                sp--;
                (*scratch).st[sp - 1] = brightness(picture_at(in.arg, (*scratch).st[sp - 1], (*scratch).st[sp]));
            }
            default {}
        }
    }
}

// The values of a formula at the point p (those it does not give are 0 or mean nothing).
fn formula(program: u32, p: vec3f) -> vec3f {
    var scratch: Scratch;
    scratch.slots[0] = p.x;
    scratch.slots[1] = p.y;
    scratch.slots[2] = p.z;
    run_program(program, &scratch);
    let results = programs[program].results;
    let last = u32(MAX_SLOTS - 1);
    return vec3f(scratch.slots[results], scratch.slots[min(results + 1u, last)], scratch.slots[min(results + 2u, last)]);
}
