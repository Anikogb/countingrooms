// benches/countingrooms_bench.rs
// ============================================================================
// Criterion Benchmark Harness — CSES 1192: Counting Rooms
// ============================================================================
//
// SETUP: To activate benchmarks, uncomment the following in Cargo.toml:
//
//   [dev-dependencies]
//   criterion = { version = "0.5", features = ["html_reports"] }
//
//   [[bench]]
//   name = "countingrooms_bench"
//   harness = false
//
// RUN: cargo bench
//
// HTML reports will appear in: target/criterion/
//
// ── Benchmark Matrix ─────────────────────────────────────────────────────────
//
//  Grid Pattern    | Scales (n×m)                | Measured
//  ─────────────── | ─────────────────────────── | ──────────────────────────
//  Full Floor      | 100², 300², 600², 1000²     | Single large BFS wave /
//                  |                             | DSU on fully connected set
//  Checkerboard    | 100², 300², 600², 1000²     | n·m/2 BFS waves (worst-case)
//                  |                             | vs many singleton DSU roots
//  Horizontal      | 100², 300², 600², 1000²     | Intermediate component count
//  Stripes         |                             | with row-boundary transitions
//
// This matrix isolates the performance differential across:
//   1. BFS frontier queue pressure (large vs tiny waves).
//   2. DSU union-find path-compression under varying cardinality.
//   3. Cache behaviour: sequential vs strided vs scattered memory access.
// ============================================================================

use countingrooms::counting_rooms::{
    bfs_frontier_enumerator, dsu_grid_partitioner,
    generate_checkerboard_grid, generate_full_floor_grid, generate_stripe_grid,
};
use criterion::{criterion_group, criterion_main, BenchmarkId, Criterion};

// ── Benchmark Scales ──────────────────────────────────────────────────────────

/// Grid side lengths to benchmark.  Squared to yield cell counts:
/// 100² = 10_000 | 300² = 90_000 | 600² = 360_000 | 1000² = 1_000_000
const BENCHMARK_SCALES: &[usize] = &[100, 300, 600, 1000];

// ── Full Floor Grid Benchmarks ────────────────────────────────────────────────

/// BFS on a fully-floor grid: single mega-wave, maximum queue pressure.
/// Tests how BFS handles a VecDeque that grows to nearly n·m in size.
fn bench_bfs_full_floor(criterion_context: &mut Criterion) {
    let mut benchmark_group = criterion_context.benchmark_group("BFS / Full Floor Grid");
    for &side_length in BENCHMARK_SCALES {
        let floor_grid = generate_full_floor_grid(side_length, side_length);
        benchmark_group.bench_with_input(
            BenchmarkId::new("BfsFrontierEnumerator", format!("{}x{}", side_length, side_length)),
            &floor_grid,
            |timer, grid| {
                timer.iter(|| bfs_frontier_enumerator(grid));
            },
        );
    }
    benchmark_group.finish();
}

/// DSU on a fully-floor grid: all cells collapse into one component.
/// Tests union-by-rank convergence on a maximally connected graph.
fn bench_dsu_full_floor(criterion_context: &mut Criterion) {
    let mut benchmark_group = criterion_context.benchmark_group("DSU / Full Floor Grid");
    for &side_length in BENCHMARK_SCALES {
        let floor_grid = generate_full_floor_grid(side_length, side_length);
        benchmark_group.bench_with_input(
            BenchmarkId::new("DsuGridPartitioner", format!("{}x{}", side_length, side_length)),
            &floor_grid,
            |timer, grid| {
                timer.iter(|| dsu_grid_partitioner(grid));
            },
        );
    }
    benchmark_group.finish();
}

// ── Checkerboard Grid Benchmarks ──────────────────────────────────────────────

/// BFS on checkerboard: n·m/2 independent seed launches, each trivial (no
/// neighbours).  Tests the overhead of the outer scan loop under maximum
/// component fragmentation.
fn bench_bfs_checkerboard(criterion_context: &mut Criterion) {
    let mut benchmark_group = criterion_context.benchmark_group("BFS / Checkerboard Grid");
    for &side_length in BENCHMARK_SCALES {
        let floor_grid = generate_checkerboard_grid(side_length, side_length);
        benchmark_group.bench_with_input(
            BenchmarkId::new("BfsFrontierEnumerator", format!("{}x{}", side_length, side_length)),
            &floor_grid,
            |timer, grid| {
                timer.iter(|| bfs_frontier_enumerator(grid));
            },
        );
    }
    benchmark_group.finish();
}

/// DSU on checkerboard: zero union operations performed (no adjacent floor
/// pairs).  Tests the pure overhead of the count-roots scan.
fn bench_dsu_checkerboard(criterion_context: &mut Criterion) {
    let mut benchmark_group = criterion_context.benchmark_group("DSU / Checkerboard Grid");
    for &side_length in BENCHMARK_SCALES {
        let floor_grid = generate_checkerboard_grid(side_length, side_length);
        benchmark_group.bench_with_input(
            BenchmarkId::new("DsuGridPartitioner", format!("{}x{}", side_length, side_length)),
            &floor_grid,
            |timer, grid| {
                timer.iter(|| dsu_grid_partitioner(grid));
            },
        );
    }
    benchmark_group.finish();
}

// ── Stripe Grid Benchmarks ────────────────────────────────────────────────────

/// BFS on stripe grid: n/2 medium-sized BFS waves (each spanning one full row).
/// Tests interaction between BFS wave size and visited_map cache behaviour.
fn bench_bfs_stripes(criterion_context: &mut Criterion) {
    let mut benchmark_group = criterion_context.benchmark_group("BFS / Stripe Grid");
    for &side_length in BENCHMARK_SCALES {
        let floor_grid = generate_stripe_grid(side_length, side_length);
        benchmark_group.bench_with_input(
            BenchmarkId::new("BfsFrontierEnumerator", format!("{}x{}", side_length, side_length)),
            &floor_grid,
            |timer, grid| {
                timer.iter(|| bfs_frontier_enumerator(grid));
            },
        );
    }
    benchmark_group.finish();
}

/// DSU on stripe grid: horizontal unions only (no cross-row unions since wall
/// rows intervene).  Tests DSU with moderate union density.
fn bench_dsu_stripes(criterion_context: &mut Criterion) {
    let mut benchmark_group = criterion_context.benchmark_group("DSU / Stripe Grid");
    for &side_length in BENCHMARK_SCALES {
        let floor_grid = generate_stripe_grid(side_length, side_length);
        benchmark_group.bench_with_input(
            BenchmarkId::new("DsuGridPartitioner", format!("{}x{}", side_length, side_length)),
            &floor_grid,
            |timer, grid| {
                timer.iter(|| dsu_grid_partitioner(grid));
            },
        );
    }
    benchmark_group.finish();
}

// ── Registration ──────────────────────────────────────────────────────────────

criterion_group!(
    bfs_benchmarks,
    bench_bfs_full_floor,
    bench_bfs_checkerboard,
    bench_bfs_stripes
);
criterion_group!(
    dsu_benchmarks,
    bench_dsu_full_floor,
    bench_dsu_checkerboard,
    bench_dsu_stripes
);
criterion_main!(bfs_benchmarks, dsu_benchmarks);
